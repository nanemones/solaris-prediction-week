"""Comprehensive unit tests for Solaris Forecast prediction-market bot."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bot.polymarket_feed import EnrichedContract, parse_clob_book
from bot.predicted_client import (
    BotStateStore,
    PredictedAPIError,
    PredictedClient,
    is_dust_position,
    round_qty_down,
)
from bot.strategy import (
    RACE_SETTLEMENT_CUTOFF_UTC,
    StrategyConfig,
    compute_bond_yield_score,
    evaluate_portfolio,
)


NOW = datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)


def make_contract(
    symbol: str,
    event_id: str,
    market_key: str,
    outcome_side: str = "no",
    best_bid: float = 0.955,
    best_ask: float = 0.960,
    days_to_expiry: float = 3.0,
    volume24hr: float = 120000.0,
    ask_depth_usd: float = 50000.0,
    bid_depth_usd: float = 50000.0,
    tradable: bool = True,
    close_only: bool = False,
    min_qty: str = "5",
    qty_increment: str = "0.01",
    name: str | None = None,
) -> EnrichedContract:
    end_dt = NOW + timedelta(days=days_to_expiry)
    spread = round(best_ask - best_bid, 6)
    mid = round(0.5 * (best_bid + best_ask), 6)
    return EnrichedContract(
        symbol=symbol,
        name=name or f"Synthetic market {symbol}?",
        event_id=event_id,
        market_key=market_key,
        outcome_side=outcome_side,
        tradable=tradable,
        close_only=close_only,
        min_qty=Decimal(min_qty),
        qty_increment=Decimal(qty_increment),
        price_increment=Decimal("0.001"),
        polymarket_market_id=market_key,
        polymarket_slug=market_key.lower(),
        clob_token_id=f"tok_{symbol}",
        end_dt=end_dt,
        days_to_expiry=days_to_expiry,
        volume24hr=volume24hr,
        liquidity_num=100000.0,
        best_bid=best_bid,
        best_ask=best_ask,
        mid=mid,
        spread=spread,
        bid_depth_usd=bid_depth_usd,
        ask_depth_usd=ask_depth_usd,
        book_source="clob",
    )


def make_account(equity: float = 100000.0, cash: float = 100000.0) -> dict:
    return {
        "equity": str(equity),
        "cash": str(cash),
        "domains": [
            {
                "domain": "cash_reserved",
                "buying_power": str(cash),
                "domain_equity": str(equity),
            }
        ],
    }


class TestBondRankingAndDiversification(unittest.TestCase):
    def test_bond_ranking_and_7_5_pct_cap_and_cutoff(self) -> None:
        # Three eligible events before cutoff, one resolving after cutoff (must be excluded)
        fast_high = make_contract(
            "EVT_FAST_NO.POLYMARKET",
            event_id="evt_fast",
            market_key="mkt_fast",
            best_bid=0.955,
            best_ask=0.960,
            days_to_expiry=1.0,
            volume24hr=250000.0,
        )
        mid_yield = make_contract(
            "EVT_MID_NO.POLYMARKET",
            event_id="evt_mid",
            market_key="mkt_mid",
            best_bid=0.965,
            best_ask=0.970,
            days_to_expiry=3.0,
            volume24hr=100000.0,
        )
        slow_low = make_contract(
            "EVT_SLOW_NO.POLYMARKET",
            event_id="evt_slow",
            market_key="mkt_slow",
            best_bid=0.988,
            best_ask=0.990,
            days_to_expiry=4.0,
            volume24hr=50000.0,
        )
        after_cutoff = make_contract(
            "EVT_LATE_NO.POLYMARKET",
            event_id="evt_late",
            market_key="mkt_late",
            best_bid=0.935,
            best_ask=0.940,
            days_to_expiry=7.5,  # after 2027-01-02T20:00:00Z
            volume24hr=500000.0,
        )
        self.assertGreaterEqual(after_cutoff.end_dt, RACE_SETTLEMENT_CUTOFF_UTC)

        state: dict = {}
        res = evaluate_portfolio(
            account=make_account(100000.0, 100000.0),
            positions=[],
            open_orders=[],
            contracts=[slow_low, after_cutoff, fast_high, mid_yield],
            state=state,
            now_utc=NOW,
        )

        symbols = [i.symbol for i in res.intents]
        self.assertEqual(
            symbols,
            [
                "EVT_FAST_NO.POLYMARKET",
                "EVT_MID_NO.POLYMARKET",
                "EVT_SLOW_NO.POLYMARKET",
            ],
        )
        for intent in res.intents:
            self.assertEqual(intent.engine, "bond_carry")
            self.assertEqual(intent.side, "buy")
            # Strict 7.5% cap = $7,500 on $100,000 equity
            self.assertLessEqual(intent.expected_notional_usd, 7500.0 + 1e-6)
            self.assertGreaterEqual(intent.qty, Decimal("5"))

    def test_max_14_events_and_80_pct_deployed_cap(self) -> None:
        contracts = [
            make_contract(
                f"EVT_{i:02d}_NO.POLYMARKET",
                event_id=f"evt_indep_{i:02d}",
                market_key=f"mkt_indep_{i:02d}",
                best_bid=0.955,
                best_ask=0.960 + (i * 0.001),
                days_to_expiry=2.0,
                volume24hr=100000.0,
            )
            for i in range(18)
        ]
        res = evaluate_portfolio(
            account=make_account(100000.0, 100000.0),
            positions=[],
            open_orders=[],
            contracts=contracts,
            state={},
            now_utc=NOW,
        )
        self.assertLessEqual(len(res.intents), 14)
        self.assertGreaterEqual(len(res.intents), 12)
        total_notional = sum(i.expected_notional_usd for i in res.intents)
        self.assertLessEqual(total_notional, 80000.0 + 1e-6)
        for intent in res.intents:
            self.assertLessEqual(intent.expected_notional_usd, 7500.0 + 1e-6)

    def test_macro_cluster_cap_prevents_geopolitical_concentration(self) -> None:
        cuba_contracts = [
            make_contract(
                f"CUBA_EVENT_{i}_NO.POLYMARKET",
                event_id=f"evt_cuba_{i}",
                market_key=f"mkt_cuba_{i}",
                name=f"Cuba event {i} by December 31, 2026?",
                best_bid=0.945,
                best_ask=0.950,
                days_to_expiry=4.0,
                volume24hr=200000.0,
            )
            for i in range(4)
        ]
        res = evaluate_portfolio(
            account=make_account(100000.0, 100000.0),
            positions=[],
            open_orders=[],
            contracts=cuba_contracts,
            state={},
            now_utc=NOW,
        )
        total_cuba = sum(i.expected_notional_usd for i in res.intents)
        self.assertLessEqual(total_cuba, 14000.0 + 1e-6)

    def test_never_holds_both_yes_and_no_without_arb(self) -> None:
        yes_c = make_contract(
            "DUAL_YES.POLYMARKET",
            event_id="evt_dual",
            market_key="mkt_dual",
            outcome_side="yes",
            best_bid=0.945,
            best_ask=0.950,
            days_to_expiry=2.0,
        )
        no_c = make_contract(
            "DUAL_NO.POLYMARKET",
            event_id="evt_dual",
            market_key="mkt_dual",
            outcome_side="no",
            best_bid=0.940,
            best_ask=0.945,
            days_to_expiry=2.0,
        )
        res = evaluate_portfolio(
            account=make_account(100000.0, 100000.0),
            positions=[],
            open_orders=[],
            contracts=[yes_c, no_c],
            state={},
            now_utc=NOW,
        )
        self.assertEqual(len(res.intents), 1)


class TestParityArbitrage(unittest.TestCase):
    def test_detects_yes_no_parity_arb_with_matched_shares(self) -> None:
        yes_c = make_contract(
            "ARB_EVENT_YES.POLYMARKET",
            event_id="evt_arb",
            market_key="mkt_arb",
            outcome_side="yes",
            best_bid=0.470,
            best_ask=0.480,
            days_to_expiry=4.0,
        )
        no_c = make_contract(
            "ARB_EVENT_NO.POLYMARKET",
            event_id="evt_arb",
            market_key="mkt_arb",
            outcome_side="no",
            best_bid=0.485,
            best_ask=0.495,
            days_to_expiry=4.0,
        )
        res = evaluate_portfolio(
            account=make_account(100000.0, 100000.0),
            positions=[],
            open_orders=[],
            contracts=[yes_c, no_c],
            state={},
            now_utc=NOW,
        )
        arb_intents = [i for i in res.intents if i.engine == "parity_arb"]
        self.assertEqual(len(arb_intents), 2)
        self.assertEqual(arb_intents[0].qty, arb_intents[1].qty)
        # Up to 5% equity per leg ($5,000)
        for intent in arb_intents:
            self.assertLessEqual(intent.expected_notional_usd, 5000.0 + 1e-6)
            self.assertGreaterEqual(intent.qty, Decimal("5"))


class TestRiskExitsAndDust(unittest.TestCase):
    def test_tail_risk_stop_triggers_below_0_85(self) -> None:
        held = make_contract(
            "BREAKING_NEWS_NO.POLYMARKET",
            event_id="evt_news",
            market_key="mkt_news",
            outcome_side="no",
            best_bid=0.810,
            best_ask=0.825,
            days_to_expiry=3.0,
        )
        positions = [
            {
                "symbol": "BREAKING_NEWS_NO.POLYMARKET",
                "asset_class": "prediction",
                "qty": "5000.129",
                "avg_entry_price": "0.960",
                "market_value": "4050.10",
            }
        ]
        state = {"entry_engines": {"BREAKING_NEWS_NO.POLYMARKET": "bond_carry"}}
        res = evaluate_portfolio(
            account=make_account(100000.0, 95000.0),
            positions=positions,
            open_orders=[],
            contracts=[held],
            state=state,
            now_utc=NOW,
        )
        self.assertEqual(len(res.intents), 1)
        intent = res.intents[0]
        self.assertEqual(intent.side, "sell")
        self.assertEqual(intent.order_type, "market")
        # Exact ROUND_DOWN to qty_increment 0.01 (never over-sells!)
        self.assertEqual(intent.qty, Decimal("5000.12"))
        self.assertIn("tail_risk_stop", intent.reason)

    def test_dust_position_treated_as_flat_no_deadlock(self) -> None:
        self.assertTrue(is_dust_position(Decimal("3.5"), Decimal("3.4")))
        self.assertTrue(is_dust_position(Decimal("10"), Decimal("4.9")))
        self.assertFalse(is_dust_position(Decimal("10"), Decimal("9.5")))

        held = make_contract(
            "DUST_POS_NO.POLYMARKET",
            event_id="evt_dust",
            market_key="mkt_dust",
            outcome_side="no",
            best_bid=0.700,
            best_ask=0.720,
            days_to_expiry=2.0,
        )
        positions = [
            {
                "symbol": "DUST_POS_NO.POLYMARKET",
                "asset_class": "prediction",
                "qty": "2.40",  # below min_qty=5
                "avg_entry_price": "0.95",
                "market_value": "1.68",
            }
        ]
        res = evaluate_portfolio(
            account=make_account(100000.0, 99998.0),
            positions=positions,
            open_orders=[],
            contracts=[held],
            state={},
            now_utc=NOW,
        )
        self.assertEqual(res.dust_positions_ignored, 1)
        self.assertEqual(res.active_positions_count, 0)
        # Must NOT emit an un-sellable sell order
        self.assertEqual(len(res.intents), 0)

    def test_early_harvest_when_better_carry_exists(self) -> None:
        held = make_contract(
            "NEAR_PAR_NO.POLYMARKET",
            event_id="evt_par",
            market_key="mkt_par",
            best_bid=0.999,
            best_ask=0.9995,
            days_to_expiry=4.0,
        )
        better = make_contract(
            "FRESH_CARRY_NO.POLYMARKET",
            event_id="evt_fresh",
            market_key="mkt_fresh",
            best_bid=0.950,
            best_ask=0.955,
            days_to_expiry=1.5,
            volume24hr=200000.0,
        )
        positions = [
            {
                "symbol": "NEAR_PAR_NO.POLYMARKET",
                "asset_class": "prediction",
                "qty": "7000",
                "avg_entry_price": "0.970",
                "market_value": "6993.0",
            }
        ]
        res = evaluate_portfolio(
            account=make_account(100000.0, 93000.0),
            positions=positions,
            open_orders=[],
            contracts=[held, better],
            state={"entry_engines": {"NEAR_PAR_NO.POLYMARKET": "bond_carry"}},
            now_utc=NOW,
        )
        sells = [i for i in res.intents if i.side == "sell"]
        buys = [i for i in res.intents if i.side == "buy"]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0].symbol, "NEAR_PAR_NO.POLYMARKET")
        self.assertIn("early_harvest", sells[0].reason)
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0].symbol, "FRESH_CARRY_NO.POLYMARKET")


class TestMeanReversionEngine3(unittest.TestCase):
    def test_activates_only_when_below_10_primary_activity_and_enforces_brackets(self) -> None:
        mid_c = make_contract(
            "MID_RANGE_YES.POLYMARKET",
            event_id="evt_mid_mr",
            market_key="mkt_mid_mr",
            outcome_side="yes",
            best_bid=0.455,
            best_ask=0.465,
            days_to_expiry=20.0,
            volume24hr=150000.0,
        )
        # Prior history centered around 0.52 with std ~0.01 -> current mid 0.46 has z << -2.0
        state = {
            "known_fills": 2,
            "price_history": {
                "MID_RANGE_YES.POLYMARKET": [0.52, 0.515, 0.525, 0.518, 0.522, 0.519, 0.521]
            },
        }
        res = evaluate_portfolio(
            account=make_account(100000.0, 100000.0),
            positions=[],
            open_orders=[],
            contracts=[mid_c],
            state=state,
            now_utc=NOW,
        )
        self.assertEqual(len(res.intents), 1)
        self.assertEqual(res.intents[0].engine, "mean_reversion")
        self.assertEqual(res.intents[0].side, "buy")
        # 2% sizing -> <= $2,000
        self.assertLessEqual(res.intents[0].expected_notional_usd, 2000.0 + 1e-6)

        # Now verify take-profit bracket (+2.0% above entry 0.465 -> >= 0.4743)
        tp_c = make_contract(
            "MID_RANGE_YES.POLYMARKET",
            event_id="evt_mid_mr",
            market_key="mkt_mid_mr",
            outcome_side="yes",
            best_bid=0.480,
            best_ask=0.490,
            days_to_expiry=20.0,
            volume24hr=150000.0,
        )
        res_tp = evaluate_portfolio(
            account=make_account(100000.0, 98000.0),
            positions=[
                {
                    "symbol": "MID_RANGE_YES.POLYMARKET",
                    "asset_class": "prediction",
                    "qty": "4300",
                    "avg_entry_price": "0.465",
                    "market_value": "2064.0",
                }
            ],
            open_orders=[],
            contracts=[tp_c],
            state=state,
            now_utc=NOW,
        )
        self.assertEqual(len(res_tp.intents), 1)
        self.assertEqual(res_tp.intents[0].side, "sell")
        self.assertIn("mr_take_profit", res_tp.intents[0].reason)


class TestClientRoundingVolumeCapAndClob(unittest.TestCase):
    def test_qty_increment_and_min_qty_and_volume_cap_retry(self) -> None:
        self.assertEqual(round_qty_down("123.459", "0.01"), Decimal("123.45"))
        self.assertEqual(round_qty_down("4.999", "0.01"), Decimal("4.99"))

        with tempfile.TemporaryDirectory() as tmp:
            store = BotStateStore(Path(tmp) / "state.json", commit8="a1b2c3d4")
            client = PredictedClient("fake-key", store)

            # Enforce min_qty >= 5 before any network call
            with self.assertRaises(ValueError):
                client.submit_order("TEST_YES.POLYMARKET", "buy", Decimal("4.99"))

            calls: list[dict] = []

            def fake_request(method: str, path: str, payload=None, retry_transient=True):
                calls.append({"method": method, "path": path, "payload": payload})
                if len(calls) == 1:
                    raise PredictedAPIError(
                        status_code=422,
                        code="volume_cap",
                        message="Order exceeds volume cap",
                        details={"max_qty": "1000.55"},
                    )
                return {"id": "ord_ok", "status": "accepted", "client_order_id": payload["client_order_id"]}

            client._request = fake_request  # type: ignore[method-assign]
            resp = client.submit_order("TEST_YES.POLYMARKET", "buy", Decimal("2500.779"))

            self.assertEqual(resp["id"], "ord_ok")
            self.assertEqual(len(calls), 2)
            first_payload = calls[0]["payload"]
            retry_payload = calls[1]["payload"]
            self.assertEqual(first_payload["asset_class"], "prediction")
            self.assertEqual(first_payload["time_in_force"], "gtc")
            self.assertEqual(first_payload["qty"], "2500.77")
            self.assertEqual(first_payload["client_order_id"], "mf1.a1b2c3d4.1")
            # 0.90 * 1000.55 = 900.495 -> ROUND_DOWN to 0.01 = 900.49
            self.assertEqual(retry_payload["qty"], "900.49")
            self.assertEqual(retry_payload["client_order_id"], "mf1.a1b2c3d4.2")
            self.assertEqual(store.data["order_seq"], 2)

    def test_parse_clob_book_handles_reverse_sorted_levels(self) -> None:
        raw_book = {
            "asset_id": "tok_123",
            "bids": [
                {"price": "0.01", "size": "1000"},
                {"price": "0.95", "size": "200"},
                {"price": "0.96", "size": "500"},
            ],
            "asks": [
                {"price": "0.99", "size": "1000"},
                {"price": "0.98", "size": "300"},
                {"price": "0.97", "size": "400"},
            ],
        }
        snap = parse_clob_book(raw_book)
        self.assertEqual(snap.best_bid, 0.96)
        self.assertEqual(snap.best_ask, 0.97)
        self.assertAlmostEqual(snap.spread or 0.0, 0.01, places=6)
        self.assertAlmostEqual(snap.ask_depth_usd, 0.97 * 400 + 0.98 * 300 + 0.99 * 1000, places=2)


class TestMainDeterminism(unittest.TestCase):
    def test_main_py_copies_predicted_json_byte_identically(self) -> None:
        root_predicted = (REPO_ROOT / "PREDICTED.json").read_bytes()
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            for out_dir in (d1, d2):
                env = os.environ.copy()
                env["MAKEFUN_OUTPUT_DIR"] = out_dir
                proc = subprocess.run(
                    [sys.executable, str(REPO_ROOT / "main.py")],
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(proc.returncode, 0)

            b1 = (Path(d1) / "PREDICTED.json").read_bytes()
            b2 = (Path(d2) / "PREDICTED.json").read_bytes()
            self.assertEqual(b1, b2)
            self.assertEqual(b1, root_predicted)
            parsed = json.loads(b1.decode("utf-8"))
            self.assertEqual(parsed["handle"], "solaris-forecast")
            self.assertTrue(parsed["receipt"]["signature"])


if __name__ == "__main__":
    unittest.main()
