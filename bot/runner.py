"""Live execution runner for Solaris Forecast on predicted.gg."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

# Allow invoking as `python3 bot/runner.py` from repo root without PYTHONPATH edits
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bot.polymarket_feed import PolymarketFeed
from bot.predicted_client import (
    BotStateStore,
    DEFAULT_API_URL,
    PredictedAPIError,
    PredictedClient,
    sanitize_commit8,
)
from bot.strategy import StrategyConfig, evaluate_portfolio


_STOP_REQUESTED = False


def _handle_signal(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def emit_event(event: str, **fields: Any) -> None:
    """Write a single structured JSON log line to stdout."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "event": event,
        **fields,
    }
    sys.stdout.write(json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n")
    sys.stdout.flush()


def detect_commit8() -> str:
    """Resolve RACE_COMMIT8 from environment or local git HEAD."""
    env_commit = os.environ.get("RACE_COMMIT8")
    if env_commit:
        return sanitize_commit8(env_commit)
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=8", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            return sanitize_commit8(out)
    except Exception:
        pass
    return "00000000"


def count_prediction_fills(orders: list[dict[str, Any]]) -> int:
    """Count filled prediction-market orders for Engine 3 pacing awareness."""
    fills = 0
    for o in orders:
        if str(o.get("asset_class") or "").lower() != "prediction":
            continue
        status = str(o.get("status") or "").lower()
        filled_qty = float(o.get("filled_qty") or 0)
        if status == "filled" or filled_qty > 0.0:
            fills += 1
    return fills


def run_cycle(
    client: PredictedClient,
    feed: PolymarketFeed,
    state_store: BotStateStore,
    config: StrategyConfig,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one full fetch -> match -> evaluate -> execute cycle."""
    account = client.get_account()
    positions = client.get_positions()
    orders = client.get_orders(limit=200)
    instruments = client.get_open_prediction_instruments(limit=500)

    if not dry_run:
        state_store.sync_sequence_from_orders(orders)
    state_store.data["known_fills"] = count_prediction_fills(orders)

    contracts, feed_stats = feed.match_and_enrich(instruments)
    emit_event("matched_contracts", **feed_stats)

    evaluation = evaluate_portfolio(
        account=account,
        positions=positions,
        open_orders=orders,
        contracts=contracts,
        state=state_store.data,
        config=config,
    )
    if not dry_run:
        state_store.save()

    emit_event(
        "cycle_evaluated",
        dry_run=dry_run,
        equity_usd=round(evaluation.equity_usd, 2),
        cash_usd=round(evaluation.cash_usd, 2),
        deployed_usd=evaluation.deployed_usd,
        active_positions=evaluation.active_positions_count,
        dust_positions_ignored=evaluation.dust_positions_ignored,
        bond_candidates=len(evaluation.bond_candidates),
        arb_opportunities=len(evaluation.arb_opportunities),
        mr_candidates=len(evaluation.mr_candidates),
        intents_count=len(evaluation.intents),
        intents=[intent.to_log_dict() for intent in evaluation.intents],
    )

    submitted = 0
    errors = 0
    for idx, intent in enumerate(evaluation.intents, start=1):
        if dry_run:
            emit_event(
                "order_submitted",
                dry_run=True,
                preview_client_order_id=state_store.peek_next_client_order_id(offset=idx),
                **intent.to_log_dict(),
            )
            continue
        try:
            resp = client.submit_order(
                symbol=intent.symbol,
                side=intent.side,
                qty=intent.qty,
                order_type=intent.order_type,
                limit_price=intent.limit_price,
                min_qty=intent.min_qty,
                qty_increment=intent.qty_increment,
            )
            submitted += 1
            emit_event(
                "order_submitted",
                dry_run=False,
                order_id=resp.get("id") or (resp.get("order") or {}).get("id"),
                client_order_id=resp.get("client_order_id")
                or (resp.get("order") or {}).get("client_order_id"),
                status=resp.get("status") or (resp.get("order") or {}).get("status"),
                **intent.to_log_dict(),
            )
        except (PredictedAPIError, ValueError, OSError) as exc:
            errors += 1
            emit_event(
                "order_error",
                symbol=intent.symbol,
                side=intent.side,
                qty=str(intent.qty),
                engine=intent.engine,
                error=str(exc),
                status_code=getattr(exc, "status_code", None),
                error_code=getattr(exc, "code", None),
            )

    return {
        "feed_stats": feed_stats,
        "intents_count": len(evaluation.intents),
        "submitted": submitted,
        "errors": errors,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solaris Forecast live prediction-market trading bot for predicted.gg"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate live markets and print order intents without submitting orders.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single evaluation cycle and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    api_key = os.environ.get("CT_API_KEY", "").strip()
    if not api_key:
        emit_event("order_error", error="CT_API_KEY environment variable is required")
        return 2

    api_url = os.environ.get("PREDICTED_API_URL", DEFAULT_API_URL).strip() or DEFAULT_API_URL
    commit8 = detect_commit8()
    poll_interval = max(15, int(os.environ.get("POLL_INTERVAL_SEC", "120")))
    state_path = os.environ.get("STATE_PATH", str(_REPO_ROOT / "state.json"))

    state_store = BotStateStore(state_path=state_path, commit8=commit8)
    client = PredictedClient(api_key=api_key, state_store=state_store, base_url=api_url)
    feed = PolymarketFeed()
    config = StrategyConfig()

    while not _STOP_REQUESTED:
        try:
            run_cycle(
                client=client,
                feed=feed,
                state_store=state_store,
                config=config,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            emit_event("order_error", stage="cycle", error=str(exc))
            if args.once:
                return 1
        if args.once or _STOP_REQUESTED:
            break
        slept = 0.0
        while slept < poll_interval and not _STOP_REQUESTED:
            step = min(1.0, poll_interval - slept)
            time.sleep(step)
            slept += step

    return 0


if __name__ == "__main__":
    sys.exit(main())
