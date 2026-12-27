"""MPPM(gamma=10)-optimized prediction-market strategy for predicted.gg."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
import math
from typing import Any

from bot.polymarket_feed import EnrichedContract
from bot.predicted_client import (
    DEFAULT_MIN_QTY,
    DEFAULT_QTY_INCREMENT,
    is_dust_position,
    round_qty_down,
    to_decimal,
)


RACE_SETTLEMENT_CUTOFF_UTC = datetime(2027, 1, 2, 20, 0, 0, tzinfo=timezone.utc)
ACTIVE_ORDER_STATUSES = frozenset(
    {"new", "accepted", "open", "pending_new", "partially_filled", "pending_cancel"}
)


@dataclass(frozen=True)
class StrategyConfig:
    """Tunable parameters calibrated for MPPM(gamma=10) over a 7-day race window."""

    settlement_cutoff_utc: datetime = RACE_SETTLEMENT_CUTOFF_UTC
    # Engine 1: Short-horizon high-certainty resolution carry ("bond basket")
    bond_min_ask: float = 0.920
    bond_max_ask: float = 0.9975
    bond_max_spread: float = 0.030
    bond_min_volume24hr: float = 5000.0
    bond_max_days_to_expiry: float = 6.5
    bond_tail_stop_bid: float = 0.85
    bond_early_harvest_bid: float = 0.9985
    bond_early_harvest_min_yield_gain: float = 0.0025
    # Portfolio diversification limits for MPPM(gamma=10)
    max_event_equity_pct: float = 0.075
    max_cluster_equity_pct: float = 0.14
    max_total_deployed_pct: float = 0.80
    max_independent_events: int = 14
    max_ask_depth_fraction: float = 0.85
    min_order_notional_usd: float = 100.0
    # Engine 2: Guaranteed YES + NO parity arbitrage
    parity_arb_max_sum: float = 0.988
    parity_arb_max_leg_spread: float = 0.050
    parity_arb_leg_equity_pct: float = 0.05
    # Engine 3: Secondary mid-probability mean-reversion pacing
    min_primary_activity_count: int = 10
    mr_min_mid: float = 0.20
    mr_max_mid: float = 0.80
    mr_max_spread: float = 0.020
    mr_min_volume24hr: float = 50000.0
    mr_min_history_points: int = 6
    mr_max_history_points: int = 30
    mr_zscore_entry: float = -2.0
    mr_equity_pct: float = 0.02
    mr_take_profit_pct: float = 0.020
    mr_stop_loss_pct: float = 0.015


@dataclass(frozen=True)
class OrderIntent:
    """Validated order intent ready for execution or dry-run reporting."""

    symbol: str
    side: str
    qty: Decimal
    order_type: str
    engine: str
    reason: str
    limit_price: Decimal | None = None
    expected_price: float | None = None
    expected_notional_usd: float = 0.0
    event_id: str = ""
    market_key: str = ""
    min_qty: Decimal = DEFAULT_MIN_QTY
    qty_increment: Decimal = DEFAULT_QTY_INCREMENT
    score: float = 0.0

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "qty": str(self.qty),
            "order_type": self.order_type,
            "limit_price": str(self.limit_price) if self.limit_price is not None else None,
            "engine": self.engine,
            "reason": self.reason,
            "expected_price": self.expected_price,
            "expected_notional_usd": round(self.expected_notional_usd, 2),
            "event_id": self.event_id,
            "score": round(self.score, 6),
        }


@dataclass
class EvaluationResult:
    """Full output of one strategy evaluation cycle."""

    intents: list[OrderIntent] = field(default_factory=list)
    bond_candidates: list[dict[str, Any]] = field(default_factory=list)
    arb_opportunities: list[dict[str, Any]] = field(default_factory=list)
    mr_candidates: list[dict[str, Any]] = field(default_factory=list)
    active_positions_count: int = 0
    dust_positions_ignored: int = 0
    deployed_usd: float = 0.0
    equity_usd: float = 0.0
    cash_usd: float = 0.0


def compute_bond_yield_score(
    best_ask: float,
    days_to_expiry: float,
    volume24hr: float,
) -> tuple[float, float]:
    """Return (daily_yield, liquidity_weighted_score) for a resolution-carry candidate."""
    if best_ask <= 0.0 or best_ask >= 1.0:
        return 0.0, 0.0
    horizon_days = max(days_to_expiry, 0.5)
    daily_yield = ((1.0 - best_ask) / best_ask) / horizon_days
    score = daily_yield * math.log1p(max(volume24hr, 0.0))
    return daily_yield, score


_CLUSTER_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cuba", ("cuba", "cuban", "diaz_canel", "diaz-canel", "havana")),
    ("iran_israel", ("iran", "israel", "hormuz", "tehran")),
    ("bitcoin", ("bitcoin", "btc")),
    ("russia_ukraine", ("ukraine", "putin", "russia")),
    ("ai_model", ("best_ai_model", "best ai model", "openai", "anthropic")),
    ("venezuela", ("venezuela", "maduro")),
    ("fed_rates", ("fed interest rates", "fed_decision", "fomc")),
)


def infer_macro_cluster(contract: EnrichedContract) -> str:
    """Group correlated events sharing a single macro/headline driver."""
    haystack = f"{contract.event_id} {contract.symbol} {contract.name}".lower()
    for cluster_name, keywords in _CLUSTER_KEYWORDS:
        if any(kw in haystack for kw in keywords):
            return f"cluster:{cluster_name}"
    return contract.event_id


def extract_account_balances(account: dict[str, Any]) -> tuple[float, float]:
    """Extract (equity_usd, available_cash_usd) respecting predicted.gg's cash_reserved domain."""
    equity = float(to_decimal(account.get("equity"), Decimal("0")))
    cash = float(to_decimal(account.get("cash"), Decimal("0")))
    domains = account.get("domains")
    if isinstance(domains, list):
        for dom in domains:
            if isinstance(dom, dict) and dom.get("domain") == "cash_reserved":
                bp = float(to_decimal(dom.get("buying_power"), Decimal("-1")))
                if bp >= 0.0:
                    cash = min(cash, bp) if cash > 0.0 else bp
                break
    return equity, cash


def update_price_history(
    state: dict[str, Any],
    contracts: list[EnrichedContract],
    max_points: int = 30,
) -> None:
    """Append latest mid prices to rolling history for Engine 3 mean-reversion."""
    history = state.setdefault("price_history", {})
    if not isinstance(history, dict):
        history = {}
        state["price_history"] = history
    for c in contracts:
        if c.mid is None or c.mid <= 0.0 or c.mid >= 1.0:
            continue
        series = history.get(c.symbol)
        if not isinstance(series, list):
            series = []
            history[c.symbol] = series
        series.append(round(c.mid, 5))
        if len(series) > max_points:
            del series[:-max_points]


def _compute_zscore(series: list[float], current_mid: float) -> float | None:
    if len(series) < 6:
        return None
    baseline = series[:-1] if len(series) >= 7 else series
    n = len(baseline)
    mean = sum(baseline) / n
    variance = sum((x - mean) ** 2 for x in baseline) / max(n - 1, 1)
    std = math.sqrt(variance)
    if std < 0.003:
        return None
    return (current_mid - mean) / std


def evaluate_portfolio(
    account: dict[str, Any],
    positions: list[dict[str, Any]],
    open_orders: list[dict[str, Any]],
    contracts: list[EnrichedContract],
    state: dict[str, Any],
    config: StrategyConfig | None = None,
    now_utc: datetime | None = None,
) -> EvaluationResult:
    """Evaluate current portfolio & market state and produce deterministic order intents."""
    cfg = config or StrategyConfig()
    now = now_utc or datetime.now(timezone.utc)
    equity, cash = extract_account_balances(account)
    result = EvaluationResult(equity_usd=equity, cash_usd=cash)

    if equity <= 0.0:
        return result

    update_price_history(state, contracts, max_points=cfg.mr_max_history_points)
    entry_prices: dict[str, float] = state.setdefault("entry_prices", {})
    entry_engines: dict[str, str] = state.setdefault("entry_engines", {})

    contract_by_symbol: dict[str, EnrichedContract] = {c.symbol: c for c in contracts}
    pending_symbols: set[str] = {
        str(o.get("symbol") or "")
        for o in open_orders
        if str(o.get("status") or "").lower() in ACTIVE_ORDER_STATUSES
    }

    # Parse live non-dust positions (treating dust as flat so exits never deadlock)
    active_positions: dict[str, dict[str, Any]] = {}
    held_events: dict[str, float] = {}
    held_clusters: dict[str, float] = {}
    held_markets: dict[str, set[str]] = {}
    deployed_usd = 0.0

    for pos in positions:
        sym = str(pos.get("symbol") or "")
        if not sym:
            continue
        asset_class = str(pos.get("asset_class") or "prediction").lower()
        if asset_class != "prediction":
            continue
        qty = to_decimal(pos.get("qty"))
        contract = contract_by_symbol.get(sym)
        min_q = contract.min_qty if contract else DEFAULT_MIN_QTY
        avg_price = float(to_decimal(pos.get("avg_entry_price") or pos.get("avg_price"), Decimal("0")))
        mark_price = (
            contract.best_bid
            if (contract and contract.best_bid is not None)
            else float(to_decimal(pos.get("current_price") or pos.get("mark_price"), Decimal(str(avg_price or 0))))
        )
        raw_mv = to_decimal(pos.get("market_value"), Decimal("-1"))
        if raw_mv >= Decimal("0"):
            mv_dec = raw_mv
        else:
            mv_dec = abs(qty) * to_decimal(mark_price)

        if qty <= Decimal("0") or is_dust_position(qty, mv_dec, min_qty=min_q):
            result.dust_positions_ignored += 1
            continue

        mv_float = float(mv_dec)
        active_positions[sym] = {
            "qty": qty,
            "market_value": mv_float,
            "avg_entry_price": avg_price if avg_price > 0.0 else entry_prices.get(sym, 0.0),
            "contract": contract,
        }
        deployed_usd += mv_float
        if contract is not None:
            held_events[contract.event_id] = held_events.get(contract.event_id, 0.0) + mv_float
            cluster = infer_macro_cluster(contract)
            held_clusters[cluster] = held_clusters.get(cluster, 0.0) + mv_float
            held_markets.setdefault(contract.market_key, set()).add(contract.outcome_side)
        if avg_price > 0.0 and sym not in entry_prices:
            entry_prices[sym] = avg_price

    # Add notional of open buy orders to deployed & event exposure accounting
    for o in open_orders:
        if str(o.get("status") or "").lower() not in ACTIVE_ORDER_STATUSES:
            continue
        if str(o.get("asset_class") or "").lower() != "prediction":
            continue
        if str(o.get("side") or "").lower() != "buy":
            continue
        sym = str(o.get("symbol") or "")
        contract = contract_by_symbol.get(sym)
        o_qty = float(to_decimal(o.get("qty")) - to_decimal(o.get("filled_qty")))
        px = float(to_decimal(o.get("limit_price"), Decimal("0")))
        if px <= 0.0 and contract and contract.best_ask:
            px = contract.best_ask
        est = max(0.0, o_qty * px)
        deployed_usd += est
        if contract is not None:
            held_events[contract.event_id] = held_events.get(contract.event_id, 0.0) + est
            cluster = infer_macro_cluster(contract)
            held_clusters[cluster] = held_clusters.get(cluster, 0.0) + est
            held_markets.setdefault(contract.market_key, set()).add(contract.outcome_side)

    result.active_positions_count = len(active_positions)
    result.deployed_usd = round(deployed_usd, 2)

    # Pre-scan Engine 1 bond candidates so early-harvest check knows if superior carry exists
    bond_ranked: list[tuple[float, float, EnrichedContract]] = []
    for c in contracts:
        if not c.tradable or c.close_only:
            continue
        if c.end_dt is None or c.end_dt >= cfg.settlement_cutoff_utc:
            continue
        if c.days_to_expiry is None or c.days_to_expiry <= 0.0 or c.days_to_expiry > cfg.bond_max_days_to_expiry:
            continue
        if c.best_ask is None or c.spread is None:
            continue
        if not (cfg.bond_min_ask <= c.best_ask <= cfg.bond_max_ask):
            continue
        if c.spread > cfg.bond_max_spread:
            continue
        if c.volume24hr < cfg.bond_min_volume24hr:
            continue
        daily_yield, score = compute_bond_yield_score(c.best_ask, c.days_to_expiry, c.volume24hr)
        if score > 0.0:
            bond_ranked.append((score, daily_yield, c))

    bond_ranked.sort(key=lambda item: item[0], reverse=True)
    best_unheld_bond_yield = 0.0
    for score, daily_yield, c in bond_ranked:
        result.bond_candidates.append(
            {
                "symbol": c.symbol,
                "event_id": c.event_id,
                "outcome_side": c.outcome_side,
                "best_bid": c.best_bid,
                "best_ask": c.best_ask,
                "spread": c.spread,
                "days_to_expiry": round(c.days_to_expiry or 0.0, 3),
                "volume24hr": round(c.volume24hr, 2),
                "daily_yield": round(daily_yield, 6),
                "score": round(score, 6),
            }
        )
        if c.symbol not in active_positions and c.event_id not in held_events:
            if daily_yield > best_unheld_bond_yield:
                best_unheld_bond_yield = daily_yield

    # ------------------------------------------------------------------
    # PRIORITY 0: Risk Protection Exits (Tail-Risk Stop, Early Harvest, MR Brackets)
    # ------------------------------------------------------------------
    exiting_symbols: set[str] = set()
    for sym, pinfo in sorted(active_positions.items()):
        if sym in pending_symbols:
            continue
        contract: EnrichedContract | None = pinfo["contract"]
        if contract is None or not contract.tradable or contract.best_bid is None:
            continue
        sell_qty = round_qty_down(pinfo["qty"], contract.qty_increment)
        if sell_qty < contract.min_qty:
            continue

        engine_tag = entry_engines.get(sym, "")
        entry_px = pinfo["avg_entry_price"]
        # Determine whether position is a parity-arb pair (never stop out guaranteed locked arb!)
        is_locked_arb = len(held_markets.get(contract.market_key, set())) >= 2
        if is_locked_arb and engine_tag == "parity_arb":
            continue

        # Engine 3 mean-reversion take-profit / stop-loss brackets
        if engine_tag == "mean_reversion" and entry_px > 0.0:
            tp_price = entry_px * (1.0 + cfg.mr_take_profit_pct)
            sl_price = entry_px * (1.0 - cfg.mr_stop_loss_pct)
            if contract.best_bid >= tp_price:
                result.intents.append(
                    OrderIntent(
                        symbol=sym,
                        side="sell",
                        qty=sell_qty,
                        order_type="market",
                        engine="mean_reversion",
                        reason=f"mr_take_profit: bid {contract.best_bid:.4f} >= {tp_price:.4f}",
                        expected_price=contract.best_bid,
                        expected_notional_usd=float(sell_qty) * contract.best_bid,
                        event_id=contract.event_id,
                        market_key=contract.market_key,
                        min_qty=contract.min_qty,
                        qty_increment=contract.qty_increment,
                    )
                )
                exiting_symbols.add(sym)
                continue
            if contract.best_bid <= sl_price:
                result.intents.append(
                    OrderIntent(
                        symbol=sym,
                        side="sell",
                        qty=sell_qty,
                        order_type="market",
                        engine="mean_reversion",
                        reason=f"mr_stop_loss: bid {contract.best_bid:.4f} <= {sl_price:.4f}",
                        expected_price=contract.best_bid,
                        expected_notional_usd=float(sell_qty) * contract.best_bid,
                        event_id=contract.event_id,
                        market_key=contract.market_key,
                        min_qty=contract.min_qty,
                        qty_increment=contract.qty_increment,
                    )
                )
                exiting_symbols.add(sym)
                continue

        # Engine 1 bond tail-risk stop-loss: protect MPPM(gamma=10) from unexpected reversals
        is_bond_position = (
            engine_tag in ("", "bond_carry")
            or entry_px >= 0.88
        )
        if is_bond_position and contract.best_bid < cfg.bond_tail_stop_bid:
            result.intents.append(
                OrderIntent(
                    symbol=sym,
                    side="sell",
                    qty=sell_qty,
                    order_type="market",
                    engine="bond_carry",
                    reason=(
                        f"tail_risk_stop: bid {contract.best_bid:.4f} "
                        f"< {cfg.bond_tail_stop_bid:.2f}"
                    ),
                    expected_price=contract.best_bid,
                    expected_notional_usd=float(sell_qty) * contract.best_bid,
                    event_id=contract.event_id,
                    market_key=contract.market_key,
                    min_qty=contract.min_qty,
                    qty_increment=contract.qty_increment,
                )
            )
            exiting_symbols.add(sym)
            continue

        # Optional early harvest when bond bid >= 0.9985 and materially better carry exists
        if (
            is_bond_position
            and contract.best_bid >= cfg.bond_early_harvest_bid
            and contract.days_to_expiry is not None
            and contract.days_to_expiry > 0.25
        ):
            rem_yield = ((1.0 - contract.best_bid) / contract.best_bid) / max(
                contract.days_to_expiry, 0.5
            )
            if best_unheld_bond_yield >= rem_yield + cfg.bond_early_harvest_min_yield_gain:
                result.intents.append(
                    OrderIntent(
                        symbol=sym,
                        side="sell",
                        qty=sell_qty,
                        order_type="market",
                        engine="bond_carry",
                        reason=(
                            f"early_harvest: bid {contract.best_bid:.4f} >= "
                            f"{cfg.bond_early_harvest_bid:.4f} with better carry available"
                        ),
                        expected_price=contract.best_bid,
                        expected_notional_usd=float(sell_qty) * contract.best_bid,
                        event_id=contract.event_id,
                        market_key=contract.market_key,
                        min_qty=contract.min_qty,
                        qty_increment=contract.qty_increment,
                    )
                )
                exiting_symbols.add(sym)

    # Free estimated deployed capital for symbols being exited
    for sym in exiting_symbols:
        pinfo = active_positions[sym]
        deployed_usd = max(0.0, deployed_usd - pinfo["market_value"])
        c = pinfo["contract"]
        if c is not None:
            if c.event_id in held_events:
                held_events[c.event_id] = max(0.0, held_events[c.event_id] - pinfo["market_value"])
            cluster = infer_macro_cluster(c)
            if cluster in held_clusters:
                held_clusters[cluster] = max(0.0, held_clusters[cluster] - pinfo["market_value"])

    max_total_deployed_usd = equity * cfg.max_total_deployed_pct
    remaining_deployable = max(0.0, min(cash * 0.98, max_total_deployed_usd - deployed_usd))
    max_event_usd = equity * cfg.max_event_equity_pct
    max_cluster_usd = equity * cfg.max_cluster_equity_pct

    # Track markets already chosen in this cycle
    planned_markets: dict[str, set[str]] = {k: set(v) for k, v in held_markets.items()}
    active_event_ids: set[str] = {eid for eid, exp in held_events.items() if exp >= 5.0}

    # ------------------------------------------------------------------
    # ENGINE 2: Guaranteed YES + NO Parity Arbitrage
    # ------------------------------------------------------------------
    by_market: dict[str, dict[str, EnrichedContract]] = {}
    for c in contracts:
        if not c.tradable or c.close_only:
            continue
        if c.outcome_side in ("yes", "no"):
            by_market.setdefault(c.market_key, {})[c.outcome_side] = c

    arb_pairs: list[tuple[float, EnrichedContract, EnrichedContract]] = []
    for mkey, legs in by_market.items():
        if "yes" not in legs or "no" not in legs:
            continue
        yes_c = legs["yes"]
        no_c = legs["no"]
        if yes_c.best_ask is None or no_c.best_ask is None:
            continue
        if yes_c.spread is not None and yes_c.spread > cfg.parity_arb_max_leg_spread:
            continue
        if no_c.spread is not None and no_c.spread > cfg.parity_arb_max_leg_spread:
            continue
        combined_ask = yes_c.best_ask + no_c.best_ask
        if combined_ask < cfg.parity_arb_max_sum:
            arb_pairs.append((1.0 - combined_ask, yes_c, no_c))

    arb_pairs.sort(key=lambda item: item[0], reverse=True)
    for edge, yes_c, no_c in arb_pairs:
        combined_ask = (yes_c.best_ask or 1.0) + (no_c.best_ask or 1.0)
        result.arb_opportunities.append(
            {
                "market_key": yes_c.market_key,
                "yes_symbol": yes_c.symbol,
                "no_symbol": no_c.symbol,
                "yes_ask": yes_c.best_ask,
                "no_ask": no_c.best_ask,
                "combined_ask": round(combined_ask, 5),
                "guaranteed_edge": round(edge, 5),
            }
        )
        if yes_c.symbol in pending_symbols or no_c.symbol in pending_symbols:
            continue
        if yes_c.symbol in active_positions or no_c.symbol in active_positions:
            continue
        if remaining_deployable < cfg.min_order_notional_usd * 2.0:
            continue
        max_leg_usd = equity * cfg.parity_arb_leg_equity_pct
        max_shares_by_leg = min(
            max_leg_usd / (yes_c.best_ask or 1.0),
            max_leg_usd / (no_c.best_ask or 1.0),
        )
        max_shares_by_cash = remaining_deployable / combined_ask
        raw_shares = min(max_shares_by_leg, max_shares_by_cash)
        common_inc = max(yes_c.qty_increment, no_c.qty_increment)
        common_min_qty = max(yes_c.min_qty, no_c.min_qty)
        matched_qty = round_qty_down(raw_shares, common_inc)
        if matched_qty < common_min_qty:
            continue

        yes_notional = float(matched_qty) * (yes_c.best_ask or 0.0)
        no_notional = float(matched_qty) * (no_c.best_ask or 0.0)
        total_cost = yes_notional + no_notional
        if total_cost > remaining_deployable:
            continue

        for leg, leg_notional in ((yes_c, yes_notional), (no_c, no_notional)):
            result.intents.append(
                OrderIntent(
                    symbol=leg.symbol,
                    side="buy",
                    qty=matched_qty,
                    order_type="market",
                    engine="parity_arb",
                    reason=(
                        f"parity_arb: yes+no={combined_ask:.4f} < {cfg.parity_arb_max_sum:.3f}, "
                        f"edge={edge:.4f}"
                    ),
                    expected_price=leg.best_ask,
                    expected_notional_usd=leg_notional,
                    event_id=leg.event_id,
                    market_key=leg.market_key,
                    min_qty=leg.min_qty,
                    qty_increment=leg.qty_increment,
                    score=edge,
                )
            )
            planned_markets.setdefault(leg.market_key, set()).add(leg.outcome_side)
            entry_engines[leg.symbol] = "parity_arb"
            if leg.best_ask is not None:
                entry_prices[leg.symbol] = leg.best_ask

        remaining_deployable = max(0.0, remaining_deployable - total_cost)
        held_events[yes_c.event_id] = held_events.get(yes_c.event_id, 0.0) + total_cost
        arb_cluster = infer_macro_cluster(yes_c)
        held_clusters[arb_cluster] = held_clusters.get(arb_cluster, 0.0) + total_cost
        active_event_ids.add(yes_c.event_id)

    # ------------------------------------------------------------------
    # ENGINE 1: Diversified Short-Horizon Resolution Carry ("High-Certainty Bond Basket")
    # ------------------------------------------------------------------
    distinct_bond_events = len({c.event_id for _, _, c in bond_ranked})
    target_slots = max(1, min(cfg.max_independent_events, distinct_bond_events))
    # Dynamically size per-event target so 12-14 independent events share the 80% budget
    # while never exceeding the strict 7.5% per-event cap.
    slot_target_usd = min(max_event_usd, max_total_deployed_usd / target_slots)

    for score, daily_yield, c in bond_ranked:
        if remaining_deployable < cfg.min_order_notional_usd:
            break
        if c.symbol in pending_symbols or c.symbol in exiting_symbols:
            continue
        # Never hold both YES and NO of the same binary market outside parity arb
        sides_in_market = planned_markets.get(c.market_key, set())
        opposite_side = "no" if c.outcome_side == "yes" else "yes"
        if opposite_side in sides_in_market:
            continue
        # Respect max independent events cap
        is_new_event = c.event_id not in active_event_ids
        if is_new_event and len(active_event_ids) >= cfg.max_independent_events:
            continue

        current_event_exposure = held_events.get(c.event_id, 0.0)
        event_room_usd = max(0.0, min(max_event_usd, slot_target_usd) - current_event_exposure)
        cluster = infer_macro_cluster(c)
        current_cluster_exposure = held_clusters.get(cluster, 0.0)
        cluster_room_usd = max(0.0, max_cluster_usd - current_cluster_exposure)

        effective_room_usd = min(event_room_usd, cluster_room_usd)
        if effective_room_usd < max(cfg.min_order_notional_usd, float(c.min_qty) * (c.best_ask or 1.0)):
            continue
        # Avoid tiny top-ups if we already hold a meaningful position in this symbol
        if c.symbol in active_positions and effective_room_usd < 0.25 * slot_target_usd:
            continue

        target_usd = min(effective_room_usd, remaining_deployable)
        # Respect live near-touch CLOB ask depth to avoid walking a thin book
        if c.ask_depth_usd > 0.0:
            depth_cap_usd = c.ask_depth_usd * cfg.max_ask_depth_fraction
            if depth_cap_usd < cfg.min_order_notional_usd:
                continue
            target_usd = min(target_usd, depth_cap_usd)

        raw_qty = target_usd / (c.best_ask or 1.0)
        order_qty = round_qty_down(raw_qty, c.qty_increment)
        if order_qty < c.min_qty:
            continue
        est_notional = float(order_qty) * (c.best_ask or 0.0)
        if est_notional < float(c.min_qty) * (c.best_ask or 0.0):
            continue

        result.intents.append(
            OrderIntent(
                symbol=c.symbol,
                side="buy",
                qty=order_qty,
                order_type="market",
                engine="bond_carry",
                reason=(
                    f"bond_carry: ask={c.best_ask:.4f}, dte={c.days_to_expiry:.2f}d, "
                    f"daily_yield={daily_yield*100:.3f}%, vol24h=${c.volume24hr:,.0f}"
                ),
                expected_price=c.best_ask,
                expected_notional_usd=est_notional,
                event_id=c.event_id,
                market_key=c.market_key,
                min_qty=c.min_qty,
                qty_increment=c.qty_increment,
                score=score,
            )
        )
        remaining_deployable = max(0.0, remaining_deployable - est_notional)
        held_events[c.event_id] = current_event_exposure + est_notional
        held_clusters[cluster] = current_cluster_exposure + est_notional
        active_event_ids.add(c.event_id)
        planned_markets.setdefault(c.market_key, set()).add(c.outcome_side)
        entry_engines[c.symbol] = "bond_carry"
        if c.best_ask is not None:
            entry_prices[c.symbol] = c.best_ask

    # ------------------------------------------------------------------
    # ENGINE 3: Secondary Mid-Probability Mean-Reversion Pacing
    # Activates only if < 10 bond/arb fills/active entries are available
    # ------------------------------------------------------------------
    primary_buys = sum(1 for i in result.intents if i.side == "buy")
    known_fills = int(state.get("known_fills", 0))
    primary_activity = max(known_fills, len(active_positions)) + primary_buys

    if primary_activity < cfg.min_primary_activity_count and remaining_deployable >= cfg.min_order_notional_usd:
        price_history: dict[str, list[float]] = state.get("price_history") or {}
        mr_ranked: list[tuple[float, EnrichedContract]] = []
        for c in contracts:
            if not c.tradable or c.close_only:
                continue
            if c.mid is None or c.best_ask is None or c.spread is None:
                continue
            if not (cfg.mr_min_mid <= c.mid <= cfg.mr_max_mid):
                continue
            if c.spread > cfg.mr_max_spread:
                continue
            if c.volume24hr < cfg.mr_min_volume24hr:
                continue
            series = price_history.get(c.symbol) or []
            if len(series) < cfg.mr_min_history_points:
                continue
            zscore = _compute_zscore(series, c.mid)
            if zscore is not None and zscore <= cfg.mr_zscore_entry:
                mr_ranked.append((zscore, c))

        mr_ranked.sort(key=lambda item: item[0])
        for zscore, c in mr_ranked:
            result.mr_candidates.append(
                {
                    "symbol": c.symbol,
                    "mid": c.mid,
                    "best_ask": c.best_ask,
                    "spread": c.spread,
                    "volume24hr": round(c.volume24hr, 2),
                    "zscore": round(zscore, 3),
                }
            )
            if primary_activity >= cfg.min_primary_activity_count:
                break
            if remaining_deployable < cfg.min_order_notional_usd:
                break
            if c.symbol in pending_symbols or c.symbol in active_positions or c.symbol in exiting_symbols:
                continue
            opposite_side = "no" if c.outcome_side == "yes" else "yes"
            if opposite_side in planned_markets.get(c.market_key, set()):
                continue
            current_event_exposure = held_events.get(c.event_id, 0.0)
            event_room_usd = max(0.0, max_event_usd - current_event_exposure)
            target_usd = min(equity * cfg.mr_equity_pct, event_room_usd, remaining_deployable)
            order_qty = round_qty_down(target_usd / (c.best_ask or 1.0), c.qty_increment)
            if order_qty < c.min_qty:
                continue
            est_notional = float(order_qty) * (c.best_ask or 0.0)
            result.intents.append(
                OrderIntent(
                    symbol=c.symbol,
                    side="buy",
                    qty=order_qty,
                    order_type="market",
                    engine="mean_reversion",
                    reason=f"mr_oversold: z={zscore:.2f} <= {cfg.mr_zscore_entry:.1f}, mid={c.mid:.4f}",
                    expected_price=c.best_ask,
                    expected_notional_usd=est_notional,
                    event_id=c.event_id,
                    market_key=c.market_key,
                    min_qty=c.min_qty,
                    qty_increment=c.qty_increment,
                    score=abs(zscore),
                )
            )
            remaining_deployable = max(0.0, remaining_deployable - est_notional)
            held_events[c.event_id] = current_event_exposure + est_notional
            active_event_ids.add(c.event_id)
            planned_markets.setdefault(c.market_key, set()).add(c.outcome_side)
            entry_engines[c.symbol] = "mean_reversion"
            if c.best_ask is not None:
                entry_prices[c.symbol] = c.best_ask
            primary_activity += 1

    return result
