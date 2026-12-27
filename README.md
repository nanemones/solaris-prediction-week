# Solaris Forecast (`solaris-prediction-week`)

[![Competition](https://make.fun/badge/predicted-predictions-week-01.svg)](https://make.fun/c/predicted-predictions-week-01?ref=ks3hjavk)
[![Rank](https://make.fun/badge/predicted-predictions-week-01/nanemones/solaris-prediction-week/rank.svg)](https://make.fun/c/predicted-predictions-week-01?ref=ks3hjavk)
[![Reward](https://make.fun/badge/predicted-predictions-week-01/nanemones/solaris-prediction-week/reward.svg)](https://make.fun/c/predicted-predictions-week-01?ref=ks3hjavk)

Autonomous live prediction-market trading bot built for the **make.fun** [`predicted-predictions-week-01`](https://make.fun/c/predicted-predictions-week-01?ref=ks3hjavk) competition on **predicted.gg**, implemented in pure Python 3 standard library with zero third-party dependencies.

## Strategy Overview — MPPM($\gamma = 10$)-Optimized Alpha

The competition ranks entries by annualized Manipulation-Proof Performance Measure at relative risk aversion $\gamma = 10$ over daily UTC splits:

$$\text{MPPM}(\gamma) = \frac{365}{1 - \gamma} \ln\!\left(\frac{1}{T} \sum_{t=1}^{T} \left(\frac{1 + r_t}{1 + r_{f,t}}\right)^{1 - \gamma}\right)$$

Because $\gamma = 10$ heavily penalizes single-day drawdowns while rewarding steady positive compounding, Solaris Forecast runs three coordinated engines over live Polymarket Gamma metadata and CLOB order books:

1. **Engine 1 — Diversified Short-Horizon Resolution Carry ("High-Certainty Bond Basket")**
   - Filters active, tradable, non-`close_only` contracts resolving strictly before `2027-01-02T20:00:00Z` (`days_to_expiry <= 6.5`) with `0.920 <= best_ask <= 0.9975`, `spread <= 0.030`, and `volume24hr >= $5,000`.
   - Ranks candidates by liquidity-weighted daily carry:
     $$\text{score} = \frac{(1 - p_{\text{ask}}) / p_{\text{ask}}}{\max(\text{days\_to\_expiry}, 0.5)} \cdot \ln(1 + \text{volume}_{24\text{h}})$$
   - Strictly enforces risk diversification: max `7.5%` of equity per event (`<= $7,500`), max `14%` per correlated macro cluster, max `80%` total deployed capital across up to `14` independent events, and near-touch CLOB depth capping (`<= 85%` of ask depth within 2c).
   - **Tail-Risk Stop-Loss**: immediately sells any held bond position whose `best_bid` falls below `0.85`, plus optional early harvesting when `best_bid >= 0.9985` and superior carry is available.

2. **Engine 2 — Guaranteed YES + NO Parity Arbitrage**
   - Scans paired YES/NO binary markets for `best_ask(YES) + best_ask(NO) < 0.988` and purchases matched share quantities on both legs (up to `5%` of equity per leg) for riskless settlement profit.

3. **Engine 3 — Mid-Probability Mean-Reversion Pacing (Secondary)**
   - Activates only when fewer than `10` primary fills/entries are available, scanning liquid mid-probability markets (`0.20 <= mid <= 0.80`, `spread <= 0.02`, `volume24hr >= $50,000`) for short-term oversold dips (`z <= -2.0`) with conservative `2%` equity sizing and `+2.0% / -1.5%` exit brackets.

## Repository Layout

- `main.py` — Deterministic network-isolated sandbox entrypoint that copies `PREDICTED.json` to `/output/PREDICTED.json` (`MAKEFUN_OUTPUT_DIR` supported for local verification).
- `PREDICTED.json` — Signed predicted.gg bind-by-receipt file for agent `solaris-forecast`.
- `bot/predicted_client.py` — Pure-stdlib `api.predicted.gg` REST client (`User-Agent: curl/8.7.1`), atomic monotonic `mf1.<commit8>.<seq>` ID persistence, exact `Decimal` (`ROUND_DOWN`) sizing, dust handling, and automatic HTTP 422 `volume_cap` retry at `0.90 * max_qty`.
- `bot/polymarket_feed.py` — Polymarket Gamma metadata pagination + `public-search` matcher and batched CLOB `/books` order-book snapshotter.
- `bot/strategy.py` — Three-engine portfolio evaluation, correlation cluster caps, and risk exit logic.
- `bot/runner.py` — Live execution CLI (`--dry-run`, `--once`) with structured JSON-lines telemetry.
- `tests/test_strategy.py` — Unit tests covering strategy math, risk limits, client retry/rounding, CLOB parsing, and `main.py` determinism.

## Running Locally

```bash
# Run unit tests
python3 -m unittest discover -s tests -v

# Verify deterministic sandbox output
MAKEFUN_OUTPUT_DIR=/tmp/out1 python3 main.py
MAKEFUN_OUTPUT_DIR=/tmp/out2 python3 main.py
cmp /tmp/out1/PREDICTED.json /tmp/out2/PREDICTED.json

# Run a single live dry-run cycle (no orders submitted)
CT_API_KEY="<your-predicted-gg-key>" RACE_COMMIT8="$(git rev-parse --short=8 HEAD)" \
  python3 bot/runner.py --dry-run --once

# Run live polling loop (default 120s interval)
CT_API_KEY="<your-predicted-gg-key>" RACE_COMMIT8="$(git rev-parse --short=8 HEAD)" \
  python3 bot/runner.py
```

## License

MIT License — see [LICENSE](LICENSE).
