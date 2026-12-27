"""Live Polymarket Gamma metadata and CLOB order-book feed (pure Python stdlib)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import json
import re
import time
from typing import Any
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

from bot.predicted_client import DEFAULT_MIN_QTY, DEFAULT_QTY_INCREMENT, USER_AGENT, to_decimal


GAMMA_API_URL = "https://gamma-api.polymarket.com"
CLOB_API_URL = "https://clob.polymarket.com"

_STOPWORDS = frozenset(
    {
        "will",
        "the",
        "be",
        "in",
        "of",
        "by",
        "on",
        "at",
        "to",
        "a",
        "an",
        "as",
        "for",
        "is",
        "or",
        "and",
        "end",
    }
)


def normalize_text(text: str | None) -> str:
    """Fold Unicode accents, lowercase, and collapse punctuation into spaces."""
    if not text:
        return ""
    ascii_text = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    )
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()


def strip_side_suffix(text: str | None) -> str:
    """Remove trailing ': Over' / ': Under' / ': Yes' / ': No' outcome labels."""
    if not text:
        return ""
    return re.sub(r"\s*:\s*(over|under|yes|no)\s*$", "", text.strip(), flags=re.IGNORECASE)


def parse_iso_utc(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 UTC timestamp string into an aware UTC datetime."""
    if not raw:
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            try:
                dt = datetime.fromisoformat(s + "T23:59:59+00:00")
            except ValueError:
                return None
        else:
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_json_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return []


def _extract_numeric_tokens(norm_text: str) -> set[str]:
    return set(re.findall(r"\b\d+\b", norm_text))


def _content_tokens(norm_text: str) -> set[str]:
    return {tok for tok in norm_text.split() if tok not in _STOPWORDS and len(tok) > 1}


@dataclass(frozen=True)
class PolymarketMarketMeta:
    """Parsed metadata for a Polymarket binary market from Gamma."""

    market_id: str
    condition_id: str
    question: str
    slug: str
    end_date_iso: str
    end_dt: datetime | None
    volume24hr: float
    liquidity_num: float
    outcomes: tuple[str, ...]
    outcome_prices: tuple[float, ...]
    clob_token_ids: tuple[str, ...]
    gamma_best_bid: float | None
    gamma_best_ask: float | None
    gamma_spread: float | None

    @classmethod
    def from_gamma(cls, item: dict[str, Any]) -> "PolymarketMarketMeta":
        outcomes = tuple(_parse_json_list(item.get("outcomes")))
        raw_prices = _parse_json_list(item.get("outcomePrices"))
        prices: list[float] = []
        for p in raw_prices:
            try:
                prices.append(float(p))
            except ValueError:
                prices.append(0.0)
        token_ids = tuple(_parse_json_list(item.get("clobTokenIds")))
        end_iso = str(item.get("endDate") or item.get("endDateIso") or "")
        end_dt = parse_iso_utc(end_iso)

        def _opt_float(key: str) -> float | None:
            v = item.get(key)
            if v is None or v == "":
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        return cls(
            market_id=str(item.get("id") or ""),
            condition_id=str(item.get("conditionId") or ""),
            question=str(item.get("question") or ""),
            slug=str(item.get("slug") or ""),
            end_date_iso=end_iso,
            end_dt=end_dt,
            volume24hr=float(_opt_float("volume24hr") or _opt_float("volume24hrClob") or 0.0),
            liquidity_num=float(_opt_float("liquidityNum") or _opt_float("liquidity") or 0.0),
            outcomes=outcomes,
            outcome_prices=tuple(prices),
            clob_token_ids=token_ids,
            gamma_best_bid=_opt_float("bestBid"),
            gamma_best_ask=_opt_float("bestAsk"),
            gamma_spread=_opt_float("spread"),
        )


@dataclass(frozen=True)
class OrderBookSnapshot:
    """Top-of-book and near-touch liquidity summary from Polymarket CLOB."""

    token_id: str
    best_bid: float | None
    best_ask: float | None
    mid: float | None
    spread: float | None
    bid_depth_usd: float
    ask_depth_usd: float
    top_bid_size: float
    top_ask_size: float
    bid_levels: int
    ask_levels: int


@dataclass(frozen=True)
class EnrichedContract:
    """predicted.gg contract joined with live Polymarket metadata and CLOB book."""

    symbol: str
    name: str
    event_id: str
    market_key: str
    outcome_side: str
    tradable: bool
    close_only: bool
    min_qty: Decimal
    qty_increment: Decimal
    price_increment: Decimal
    polymarket_market_id: str
    polymarket_slug: str
    clob_token_id: str
    end_dt: datetime | None
    days_to_expiry: float | None
    volume24hr: float
    liquidity_num: float
    best_bid: float | None
    best_ask: float | None
    mid: float | None
    spread: float | None
    bid_depth_usd: float
    ask_depth_usd: float
    book_source: str


def parse_clob_book(book: dict[str, Any]) -> OrderBookSnapshot:
    """Parse a single Polymarket CLOB /books payload safely regardless of level sort order."""
    token_id = str(book.get("asset_id") or book.get("token_id") or "")
    bids_raw = book.get("bids") or []
    asks_raw = book.get("asks") or []

    bids: list[tuple[float, float]] = []
    for lvl in bids_raw:
        try:
            price = float(lvl["price"])
            size = float(lvl["size"])
            if 0.0 < price < 1.0 and size > 0.0:
                bids.append((price, size))
        except (KeyError, TypeError, ValueError):
            continue

    asks: list[tuple[float, float]] = []
    for lvl in asks_raw:
        try:
            price = float(lvl["price"])
            size = float(lvl["size"])
            if 0.0 < price < 1.0 and size > 0.0:
                asks.append((price, size))
        except (KeyError, TypeError, ValueError):
            continue

    # CLOB /books returns bids ascending and asks descending; sort explicitly.
    bids.sort(key=lambda x: x[0], reverse=True)
    asks.sort(key=lambda x: x[0])

    best_bid = bids[0][0] if bids else None
    top_bid_size = bids[0][1] if bids else 0.0
    best_ask = asks[0][0] if asks else None
    top_ask_size = asks[0][1] if asks else 0.0

    mid: float | None = None
    spread: float | None = None
    if best_bid is not None and best_ask is not None and best_ask >= best_bid:
        mid = 0.5 * (best_bid + best_ask)
        spread = round(best_ask - best_bid, 6)
    elif best_ask is not None:
        mid = best_ask
    elif best_bid is not None:
        mid = best_bid

    bid_depth_usd = 0.0
    if best_bid is not None:
        bid_cutoff = max(0.0, best_bid - 0.02)
        bid_depth_usd = sum(p * s for p, s in bids if p >= bid_cutoff)

    ask_depth_usd = 0.0
    if best_ask is not None:
        ask_cutoff = min(1.0, best_ask + 0.02)
        ask_depth_usd = sum(p * s for p, s in asks if p <= ask_cutoff)

    return OrderBookSnapshot(
        token_id=token_id,
        best_bid=best_bid,
        best_ask=best_ask,
        mid=mid,
        spread=spread,
        bid_depth_usd=round(bid_depth_usd, 2),
        ask_depth_usd=round(ask_depth_usd, 2),
        top_bid_size=round(top_bid_size, 4),
        top_ask_size=round(top_ask_size, 4),
        bid_levels=len(bids),
        ask_levels=len(asks),
    )


class PolymarketFeed:
    """Fetches Gamma metadata and live CLOB order books for predicted.gg contracts."""

    def __init__(
        self,
        gamma_url: str = GAMMA_API_URL,
        clob_url: str = CLOB_API_URL,
        timeout_sec: float = 20.0,
        max_gamma_markets: int = 3000,
    ) -> None:
        self.gamma_url = gamma_url.rstrip("/")
        self.clob_url = clob_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_gamma_markets = max_gamma_markets

    def _http_json(
        self,
        url: str,
        method: str = "GET",
        payload: Any = None,
        retries: int = 2,
    ) -> Any:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if body is not None:
            headers["Content-Type"] = "application/json"

        last_err: Exception | None = None
        for attempt in range(retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else []
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))
                    continue
                raise
        if last_err is not None:
            raise last_err
        return []

    def fetch_gamma_markets(
        self,
        target_norms: set[str] | None = None,
        page_size: int = 200,
        min_markets_before_early_stop: int = 600,
    ) -> list[PolymarketMarketMeta]:
        """Paginate active Gamma markets ordered by 24h volume descending."""
        markets: list[PolymarketMarketMeta] = []
        seen_ids: set[str] = set()
        matched_norms: set[str] = set()
        offset = 0

        while offset < self.max_gamma_markets:
            url = (
                f"{self.gamma_url}/markets?active=true&closed=false"
                f"&limit={page_size}&offset={offset}&order=volume24hr&ascending=false"
            )
            page = self._http_json(url)
            if not isinstance(page, list) or not page:
                break
            for raw in page:
                if not isinstance(raw, dict):
                    continue
                meta = PolymarketMarketMeta.from_gamma(raw)
                if not meta.market_id or meta.market_id in seen_ids:
                    continue
                seen_ids.add(meta.market_id)
                markets.append(meta)
                if target_norms is not None:
                    nq = normalize_text(meta.question)
                    if nq in target_norms:
                        matched_norms.add(nq)
            offset += len(page)
            if (
                target_norms
                and offset >= min_markets_before_early_stop
                and len(matched_norms) >= len(target_norms)
            ):
                break
        return markets

    def search_gamma_question(self, query: str) -> list[PolymarketMarketMeta]:
        """Fallback targeted search on Gamma public-search for unmatched contracts."""
        cleaned = strip_side_suffix(query).strip()
        if not cleaned:
            return []
        url = f"{self.gamma_url}/public-search?q={urllib.parse.quote(cleaned)}"
        try:
            data = self._http_json(url, retries=1)
        except Exception:
            return []
        out: list[PolymarketMarketMeta] = []
        if isinstance(data, dict):
            for ev in data.get("events") or []:
                if isinstance(ev, dict):
                    for m in ev.get("markets") or []:
                        if isinstance(m, dict) and not m.get("closed"):
                            out.append(PolymarketMarketMeta.from_gamma(m))
        return out

    def fetch_order_books(
        self,
        token_ids: list[str],
        batch_size: int = 40,
    ) -> dict[str, OrderBookSnapshot]:
        """Fetch live CLOB order books in batches via POST /books."""
        unique_ids = list(dict.fromkeys(tid for tid in token_ids if tid))
        books: dict[str, OrderBookSnapshot] = {}
        for i in range(0, len(unique_ids), batch_size):
            batch = unique_ids[i : i + batch_size]
            payload = [{"token_id": tid} for tid in batch]
            try:
                resp = self._http_json(
                    f"{self.clob_url}/books", method="POST", payload=payload, retries=2
                )
            except Exception:
                continue
            if not isinstance(resp, list):
                continue
            for raw_book in resp:
                if not isinstance(raw_book, dict):
                    continue
                snap = parse_clob_book(raw_book)
                if snap.token_id:
                    books[snap.token_id] = snap
        return books

    @staticmethod
    def _resolve_token_index(meta: PolymarketMarketMeta, outcome_side: str) -> int | None:
        side = outcome_side.strip().lower()
        outcomes_lower = [o.strip().lower() for o in meta.outcomes]
        if side == "yes":
            for idx, label in enumerate(outcomes_lower):
                if label in ("yes", "over"):
                    return idx
            return 0 if len(meta.clob_token_ids) >= 2 else None
        if side == "no":
            for idx, label in enumerate(outcomes_lower):
                if label in ("no", "under"):
                    return idx
            return 1 if len(meta.clob_token_ids) >= 2 else None
        return None

    @staticmethod
    def _match_single(
        name: str,
        symbol: str,
        by_norm_q: dict[str, PolymarketMarketMeta],
        by_slug: dict[str, PolymarketMarketMeta],
        all_markets: list[PolymarketMarketMeta],
    ) -> PolymarketMarketMeta | None:
        nq = normalize_text(name)
        if nq in by_norm_q:
            return by_norm_q[nq]

        stripped = normalize_text(strip_side_suffix(name))
        if stripped in by_norm_q:
            return by_norm_q[stripped]

        # Try matching predicted.gg symbol base against Polymarket slug
        sym_base = symbol.split(".")[0]
        sym_base = re.sub(r"_(YES|NO)$", "", sym_base, flags=re.IGNORECASE)
        sym_slug = sym_base.lower().replace("_", "-")
        if sym_slug in by_slug:
            return by_slug[sym_slug]

        # Conservative fuzzy match requiring identical numeric tokens (years/dates/strikes)
        target_nums = _extract_numeric_tokens(stripped or nq)
        target_tokens = _content_tokens(stripped or nq)
        if not target_tokens:
            return None

        best_meta: PolymarketMarketMeta | None = None
        best_score = 0.0
        for meta in all_markets:
            cand_norm = normalize_text(meta.question)
            if _extract_numeric_tokens(cand_norm) != target_nums:
                continue
            cand_tokens = _content_tokens(cand_norm)
            if not cand_tokens:
                continue
            inter = len(target_tokens & cand_tokens)
            union = len(target_tokens | cand_tokens)
            score = inter / union if union else 0.0
            if score > best_score:
                best_score = score
                best_meta = meta
        if best_score >= 0.80:
            return best_meta
        return None

    def match_and_enrich(
        self,
        instruments: list[dict[str, Any]],
        now_utc: datetime | None = None,
    ) -> tuple[list[EnrichedContract], dict[str, Any]]:
        """Match predicted.gg instruments to Polymarket Gamma metadata and live CLOB books."""
        now = now_utc or datetime.now(timezone.utc)
        target_norms = {
            normalize_text(strip_side_suffix(str(inst.get("name") or "")))
            for inst in instruments
            if inst.get("name")
        }
        target_norms.discard("")

        gamma_markets = self.fetch_gamma_markets(target_norms=target_norms)
        by_norm_q: dict[str, PolymarketMarketMeta] = {}
        by_slug: dict[str, PolymarketMarketMeta] = {}
        for m in gamma_markets:
            nq = normalize_text(m.question)
            if nq and nq not in by_norm_q:
                by_norm_q[nq] = m
            if m.slug and m.slug.lower() not in by_slug:
                by_slug[m.slug.lower()] = m

        matched_meta: dict[str, PolymarketMarketMeta] = {}
        unmatched_insts: list[dict[str, Any]] = []
        for inst in instruments:
            sym = str(inst.get("symbol") or "")
            name = str(inst.get("name") or "")
            meta = self._match_single(name, sym, by_norm_q, by_slug, gamma_markets)
            if meta is not None:
                matched_meta[sym] = meta
            else:
                unmatched_insts.append(inst)

        # Fallback targeted public-search for remaining unmatched unique questions (capped to stay fast)
        searched_queries: set[str] = set()
        for inst in unmatched_insts:
            sym = str(inst.get("symbol") or "")
            name = str(inst.get("name") or "")
            q_key = normalize_text(strip_side_suffix(name))
            if q_key in searched_queries or len(searched_queries) >= 12:
                continue
            searched_queries.add(q_key)
            extra = self.search_gamma_question(name)
            for m in extra:
                nq = normalize_text(m.question)
                if nq and nq not in by_norm_q:
                    by_norm_q[nq] = m
                    gamma_markets.append(m)
                if m.slug and m.slug.lower() not in by_slug:
                    by_slug[m.slug.lower()] = m

        for inst in unmatched_insts:
            sym = str(inst.get("symbol") or "")
            name = str(inst.get("name") or "")
            meta = self._match_single(name, sym, by_norm_q, by_slug, gamma_markets)
            if meta is not None:
                matched_meta[sym] = meta

        # Collect CLOB token IDs for matched contracts
        token_by_symbol: dict[str, str] = {}
        for inst in instruments:
            sym = str(inst.get("symbol") or "")
            meta = matched_meta.get(sym)
            if meta is None:
                continue
            side = str(inst.get("outcome_side") or "").lower()
            idx = self._resolve_token_index(meta, side)
            if idx is not None and idx < len(meta.clob_token_ids):
                token_by_symbol[sym] = meta.clob_token_ids[idx]

        books = self.fetch_order_books(list(token_by_symbol.values()))

        enriched: list[EnrichedContract] = []
        clob_matched = 0
        for inst in instruments:
            sym = str(inst.get("symbol") or "")
            meta = matched_meta.get(sym)
            token_id = token_by_symbol.get(sym, "")
            if meta is None or not token_id:
                continue
            side = str(inst.get("outcome_side") or "").lower()
            snap = books.get(token_id)

            best_bid: float | None = None
            best_ask: float | None = None
            mid: float | None = None
            spread: float | None = None
            bid_depth_usd = 0.0
            ask_depth_usd = 0.0
            book_source = "clob"

            if snap is not None and (snap.best_bid is not None or snap.best_ask is not None):
                best_bid = snap.best_bid
                best_ask = snap.best_ask
                mid = snap.mid
                spread = snap.spread
                bid_depth_usd = snap.bid_depth_usd
                ask_depth_usd = snap.ask_depth_usd
                clob_matched += 1
            else:
                book_source = "gamma_fallback"
                idx = self._resolve_token_index(meta, side)
                if idx is not None and idx < len(meta.outcome_prices):
                    px = meta.outcome_prices[idx]
                    if 0.0 < px < 1.0:
                        mid = px
                        best_bid = max(0.001, round(px - 0.005, 4))
                        best_ask = min(0.999, round(px + 0.005, 4))
                        spread = round(best_ask - best_bid, 4)

            days_to_expiry: float | None = None
            if meta.end_dt is not None:
                days_to_expiry = (meta.end_dt - now).total_seconds() / 86400.0

            market_key = meta.condition_id or meta.market_id or normalize_text(
                strip_side_suffix(str(inst.get("name") or sym))
            )
            enriched.append(
                EnrichedContract(
                    symbol=sym,
                    name=str(inst.get("name") or ""),
                    event_id=str(inst.get("event_id") or market_key),
                    market_key=market_key,
                    outcome_side=side,
                    tradable=bool(inst.get("tradable", True)),
                    close_only=bool(inst.get("close_only", False)),
                    min_qty=to_decimal(inst.get("min_qty"), DEFAULT_MIN_QTY),
                    qty_increment=to_decimal(inst.get("qty_increment"), DEFAULT_QTY_INCREMENT),
                    price_increment=to_decimal(inst.get("price_increment"), Decimal("0.001")),
                    polymarket_market_id=meta.market_id,
                    polymarket_slug=meta.slug,
                    clob_token_id=token_id,
                    end_dt=meta.end_dt,
                    days_to_expiry=days_to_expiry,
                    volume24hr=meta.volume24hr,
                    liquidity_num=meta.liquidity_num,
                    best_bid=best_bid,
                    best_ask=best_ask,
                    mid=mid,
                    spread=spread,
                    bid_depth_usd=bid_depth_usd,
                    ask_depth_usd=ask_depth_usd,
                    book_source=book_source,
                )
            )

        stats = {
            "total_instruments": len(instruments),
            "gamma_markets_fetched": len(gamma_markets),
            "matched_contracts": len(enriched),
            "clob_books_matched": clob_matched,
            "match_rate_pct": round(100.0 * len(enriched) / max(len(instruments), 1), 2),
        }
        return enriched, stats
