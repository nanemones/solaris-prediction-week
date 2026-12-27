"""Pure Python stdlib REST client for predicted.gg prediction market execution."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_DOWN
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_API_URL = "https://api.predicted.gg"
USER_AGENT = "curl/8.7.1"
DEFAULT_MIN_QTY = Decimal("5")
DEFAULT_QTY_INCREMENT = Decimal("0.01")
DEFAULT_DUST_VALUE_USD = Decimal("5.0")

_TAG_PATTERN = re.compile(r"^mf1\.([0-9a-fA-F]{6,16})\.(\d+)$")


class PredictedAPIError(RuntimeError):
    """Structured error returned by the predicted.gg HTTP API."""

    def __init__(
        self,
        status_code: int,
        message: str,
        code: str = "",
        details: dict[str, Any] | None = None,
        raw_body: str = "",
    ) -> None:
        super().__init__(f"HTTP {status_code} ({code or 'api_error'}): {message}")
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}
        self.raw_body = raw_body


def to_decimal(value: Any, default: Decimal = Decimal("0")) -> Decimal:
    """Safely convert strings, ints, or floats to Decimal."""
    if value is None or value == "":
        return default
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return default


def round_qty_down(
    qty: Decimal | float | str,
    qty_increment: Decimal | float | str = DEFAULT_QTY_INCREMENT,
) -> Decimal:
    """Round a share quantity down to an exact multiple of qty_increment."""
    q = to_decimal(qty)
    inc = to_decimal(qty_increment, DEFAULT_QTY_INCREMENT)
    if q <= Decimal("0") or inc <= Decimal("0"):
        return Decimal("0")
    steps = (q / inc).to_integral_value(rounding=ROUND_DOWN)
    return (steps * inc).quantize(inc, rounding=ROUND_DOWN)


def format_decimal(value: Decimal) -> str:
    """Format a Decimal cleanly without scientific notation or trailing zeros."""
    normalized = value.normalize()
    sign, digits, exponent = normalized.as_tuple()
    if exponent >= 0:
        out = f"{normalized:f}"
    else:
        out = f"{normalized:f}".rstrip("0").rstrip(".")
    if out in ("", "-0"):
        return "0"
    return out


def is_dust_position(
    qty: Decimal | float | str,
    market_value: Decimal | float | str,
    min_qty: Decimal | float | str = DEFAULT_MIN_QTY,
    min_value_usd: Decimal | float | str = DEFAULT_DUST_VALUE_USD,
) -> bool:
    """Return True if a position is too small to sell cleanly and should be treated as flat."""
    q = abs(to_decimal(qty))
    mv = abs(to_decimal(market_value))
    mq = to_decimal(min_qty, DEFAULT_MIN_QTY)
    mv_floor = to_decimal(min_value_usd, DEFAULT_DUST_VALUE_USD)
    return q < mq or mv < mv_floor


def sanitize_commit8(commit_sha: str | None) -> str:
    """Normalize RACE_COMMIT8 into an 8-character lowercase hex string."""
    raw = (commit_sha or "").strip().lower()
    cleaned = re.sub(r"[^0-9a-f]", "", raw)
    if len(cleaned) >= 8:
        return cleaned[:8]
    if cleaned:
        return cleaned.ljust(8, "0")
    return "00000000"


class BotStateStore:
    """Atomic JSON state persistence for monotonic client_order_id and strategy memory."""

    def __init__(self, state_path: str | Path, commit8: str) -> None:
        self.path = Path(state_path)
        self.commit8 = sanitize_commit8(commit8)
        self.data: dict[str, Any] = {
            "order_seq": 0,
            "commit8": self.commit8,
            "price_history": {},
            "entry_prices": {},
            "entry_engines": {},
            "known_fills": 0,
        }
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(loaded, dict):
            self.data.update(loaded)
            self.data["order_seq"] = max(0, int(self.data.get("order_seq", 0)))
            self.data["commit8"] = self.commit8

    def save(self) -> None:
        """Persist state atomically via temp file + os.replace."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps(self.data, indent=2, sort_keys=True)
        tmp_path.write_text(payload, encoding="utf-8")
        os.replace(tmp_path, self.path)

    def sync_sequence_from_orders(self, orders: list[dict[str, Any]]) -> int:
        """Advance local order_seq if remote orders already carry higher tags."""
        highest = int(self.data.get("order_seq", 0))
        for order in orders:
            coid = str(order.get("client_order_id") or "")
            m = _TAG_PATTERN.match(coid)
            if m:
                seq_num = int(m.group(2))
                if seq_num > highest:
                    highest = seq_num
        if highest > int(self.data.get("order_seq", 0)):
            self.data["order_seq"] = highest
            self.save()
        return highest

    def next_client_order_id(self) -> str:
        """Increment, persist, and return the next monotonic mf1.<commit8>.<seq> ID."""
        seq = int(self.data.get("order_seq", 0)) + 1
        self.data["order_seq"] = seq
        self.save()
        return f"mf1.{self.commit8}.{seq}"

    def peek_next_client_order_id(self, offset: int = 1) -> str:
        """Preview a future client_order_id without mutating disk state (dry-run)."""
        seq = int(self.data.get("order_seq", 0)) + max(1, offset)
        return f"mf1.{self.commit8}.{seq}"


class PredictedClient:
    """HTTP client for api.predicted.gg with volume_cap handling and Decimal safety."""

    def __init__(
        self,
        api_key: str,
        state_store: BotStateStore,
        base_url: str = DEFAULT_API_URL,
        timeout_sec: float = 20.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key.strip()
        self.state_store = state_store
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _headers(self, has_body: bool = False) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        return headers

    def _parse_error(self, status_code: int, raw_body: str) -> PredictedAPIError:
        code = ""
        message = raw_body[:300] if raw_body else f"HTTP {status_code}"
        details: dict[str, Any] = {}
        try:
            parsed = json.loads(raw_body)
            if isinstance(parsed, dict):
                err_obj = parsed.get("error")
                if isinstance(err_obj, dict):
                    code = str(err_obj.get("code") or parsed.get("code") or "")
                    message = str(err_obj.get("message") or parsed.get("message") or message)
                    if isinstance(err_obj.get("details"), dict):
                        details = err_obj["details"]
                else:
                    code = str(parsed.get("code") or parsed.get("error") or "")
                    message = str(parsed.get("message") or parsed.get("detail") or message)
                if not details and isinstance(parsed.get("details"), dict):
                    details = parsed["details"]
        except json.JSONDecodeError:
            pass
        return PredictedAPIError(
            status_code=status_code,
            message=message,
            code=code,
            details=details,
            raw_body=raw_body,
        )

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        retry_transient: bool = True,
    ) -> Any:
        url = f"{self.base_url}{path}"
        body_bytes = json.dumps(payload).encode("utf-8") if payload is not None else None
        attempts = self.max_retries if retry_transient else 1

        last_err: Exception | None = None
        for attempt in range(attempts):
            req = urllib.request.Request(
                url,
                data=body_bytes,
                headers=self._headers(has_body=body_bytes is not None),
                method=method,
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except urllib.error.HTTPError as exc:
                raw_body = ""
                try:
                    raw_body = exc.read().decode("utf-8", errors="replace")
                except OSError:
                    pass
                api_err = self._parse_error(exc.code, raw_body)
                if retry_transient and exc.code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                    time.sleep(min(2.0 ** attempt, 6.0))
                    last_err = api_err
                    continue
                raise api_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if retry_transient and attempt + 1 < attempts:
                    time.sleep(min(2.0 ** attempt, 6.0))
                    continue
                raise
        if last_err is not None:
            raise last_err
        return {}

    def get_account(self) -> dict[str, Any]:
        resp = self._request("GET", "/v1/account")
        return resp if isinstance(resp, dict) else {}

    def get_positions(self) -> list[dict[str, Any]]:
        resp = self._request("GET", "/v1/positions")
        if isinstance(resp, list):
            return resp
        if isinstance(resp, dict):
            items = resp.get("items") or resp.get("positions") or []
            return items if isinstance(items, list) else []
        return []

    def get_orders(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        params: dict[str, str] = {"limit": str(limit)}
        if status:
            params["status"] = status
        query = urllib.parse.urlencode(params)
        resp = self._request("GET", f"/v1/orders?{query}")
        if isinstance(resp, list):
            return resp
        if isinstance(resp, dict):
            items = resp.get("items") or resp.get("orders") or []
            return items if isinstance(items, list) else []
        return []

    def get_open_prediction_instruments(self, limit: int = 500) -> list[dict[str, Any]]:
        all_items: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        while True:
            params: dict[str, str] = {
                "asset_class": "prediction",
                "resolution_status": "open",
                "limit": str(limit),
            }
            if cursor:
                params["cursor"] = cursor
            query = urllib.parse.urlencode(params)
            resp = self._request("GET", f"/v1/instruments?{query}")
            if isinstance(resp, list):
                all_items.extend(resp)
                break
            if not isinstance(resp, dict):
                break
            batch = resp.get("items") or resp.get("instruments") or []
            if isinstance(batch, list):
                all_items.extend(batch)
            has_more = bool(resp.get("has_more"))
            next_cursor = resp.get("next_cursor")
            if not has_more or not next_cursor or str(next_cursor) in seen_cursors:
                break
            seen_cursors.add(str(next_cursor))
            cursor = str(next_cursor)
        return all_items

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        safe_id = urllib.parse.quote(order_id, safe="")
        resp = self._request("DELETE", f"/v1/orders/{safe_id}", retry_transient=False)
        return resp if isinstance(resp, dict) else {}

    def submit_order(
        self,
        symbol: str,
        side: str,
        qty: Decimal | float | str,
        order_type: str = "market",
        limit_price: Decimal | float | str | None = None,
        min_qty: Decimal | float | str = DEFAULT_MIN_QTY,
        qty_increment: Decimal | float | str = DEFAULT_QTY_INCREMENT,
    ) -> dict[str, Any]:
        """Submit a prediction-market order with GTC, monotonic mf1 tag, and 422 volume_cap retry."""
        side_norm = side.strip().lower()
        if side_norm not in ("buy", "sell"):
            raise ValueError(f"Unsupported order side: {side}")
        order_type_norm = order_type.strip().lower()
        if order_type_norm not in ("market", "limit"):
            raise ValueError(f"Unsupported order type: {order_type}")

        min_q = to_decimal(min_qty, DEFAULT_MIN_QTY)
        inc = to_decimal(qty_increment, DEFAULT_QTY_INCREMENT)
        rounded_qty = round_qty_down(qty, inc)
        if rounded_qty < min_q:
            raise ValueError(
                f"Rounded quantity {rounded_qty} for {symbol} is below min_qty {min_q}"
            )

        def _build_payload(order_qty: Decimal, coid: str) -> dict[str, Any]:
            body: dict[str, Any] = {
                "symbol": symbol,
                "asset_class": "prediction",
                "side": side_norm,
                "type": order_type_norm,
                "qty": format_decimal(order_qty),
                "time_in_force": "gtc",
                "client_order_id": coid,
            }
            if order_type_norm == "limit" and limit_price is not None:
                lp = to_decimal(limit_price)
                if lp > Decimal("0"):
                    body["limit_price"] = format_decimal(lp)
            return body

        coid = self.state_store.next_client_order_id()
        payload = _build_payload(rounded_qty, coid)
        try:
            resp = self._request("POST", "/v1/orders", payload=payload, retry_transient=False)
            return resp if isinstance(resp, dict) else {"raw": resp}
        except PredictedAPIError as exc:
            if not self._is_volume_cap_error(exc):
                raise
            max_qty_val = self._extract_max_qty(exc)
            if max_qty_val is None or max_qty_val <= Decimal("0"):
                raise
            scaled_qty = round_qty_down(max_qty_val * Decimal("0.90"), inc)
            if scaled_qty < min_q or scaled_qty >= rounded_qty:
                raise
            retry_coid = self.state_store.next_client_order_id()
            retry_payload = _build_payload(scaled_qty, retry_coid)
            resp = self._request("POST", "/v1/orders", payload=retry_payload, retry_transient=False)
            return resp if isinstance(resp, dict) else {"raw": resp}

    @staticmethod
    def _is_volume_cap_error(exc: PredictedAPIError) -> bool:
        if exc.status_code != 422:
            return False
        haystack = f"{exc.code} {exc.message} {exc.raw_body}".lower()
        return "volume_cap" in haystack or "max_qty" in exc.details

    @staticmethod
    def _extract_max_qty(exc: PredictedAPIError) -> Decimal | None:
        raw_val = exc.details.get("max_qty")
        if raw_val is not None:
            parsed = to_decimal(raw_val, Decimal("-1"))
            if parsed > Decimal("0"):
                return parsed
        match = re.search(r'"max_qty"\s*:\s*"?([0-9]+(?:\.[0-9]+)?)"?', exc.raw_body)
        if match:
            parsed = to_decimal(match.group(1), Decimal("-1"))
            if parsed > Decimal("0"):
                return parsed
        return None
