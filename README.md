# quantfolio — Portfolio Risk & Options Backtesting Engine

A locally-run Python tool that computes portfolio risk metrics from real
brokerage transaction history and backtests options strategies — built
deliberately at **zero recurring cost**: no paid data feeds, no API keys, no
hosting, no database server.

Companion project to [Bullflow] (real-time options-flow alerts); this is the
non-real-time analytics counterpart.

## What it does

- **Portfolio ingestion** — parses raw Schwab transaction-history CSV exports
  (preamble lines, `$`/parenthesis number formats, `as of` dates, OCC-style
  option symbols) into a normalized transaction table
- **Risk analytics** — flow-adjusted daily returns, then Sharpe, Sortino,
  annualized return/volatility, max drawdown, beta & correlation vs SPY
- **Position sizing** — Kelly criterion (full/half, capped, long-only) and
  inverse-volatility target weighting
- **Options backtesting** — systematic covered calls and vertical spreads
  (put credit / call debit), rolled on a fixed cadence, priced with a custom
  vectorized Black-Scholes engine (price, greeks, implied vol via Brent,
  delta→strike inversion) — all unit-tested against known values, put-call
  parity, and finite-difference greeks
- **Reports** — PNG charts (equity curve + drawdown, strategy vs buy-and-hold)
  and metrics tables (CSV + markdown) written to `reports/`

## Honest limitation: synthetic options pricing

Free historical **options-chain** data does not exist, so options are priced
synthetically: Black-Scholes on real underlying price history, using rolling
21-day realized volatility scaled by a configurable premium factor
(default 1.1×) to approximate the usual IV > RV spread.

What this misses: volatility smile/skew, bid-ask spreads and slippage,
early exercise/assignment mechanics, and IV dynamics around earnings/events.
Backtest results are a **model-world approximation** for comparing strategy
mechanics — not a claim about realized historical P&L, and not investment
advice.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # 40 tests, ~2s, no network needed

# Risk report from a Schwab CSV (sample fixture included)
quantfolio risk --csv data/fixtures/sample_schwab_transactions.csv

# Options strategy backtests (fetches free daily data via yfinance, cached locally)
quantfolio backtest --ticker SPY --strategy covered-call --start 2022-01-01
quantfolio backtest --ticker SPY --strategy put-credit-spread --start 2022-01-01 --delta 0.25 --width 0.05
```

Outputs land in `reports/`. First run fetches prices from yfinance; afterwards
everything runs offline from the parquet cache in `data/cache/`.

To use your own data: Schwab → History → Export, save the CSV anywhere
(e.g. `data/private/`, which is gitignored) and point `--csv` at it.

## Design notes

- `src/` layout, installable package with a console entry point
- **Flow-adjusted returns**: deposits and purchases are stripped out of the
  daily return calc, so adding money never shows up as "performance"
- **Local parquet price cache** keyed by ticker with range-aware invalidation —
  fast reruns, offline-friendly, and gentle on the free data source
- **Vectorized pricing kernel** with correct expiry/zero-vol limits, dividend
  yield support, and a delta-targeted strike selector used by the backtester
- Backtests run in seconds on a laptop; no GPU, no server

```
src/quantfolio/
├── data/schwab.py       Schwab CSV → normalized transactions
├── data/prices.py       yfinance fetch + parquet cache, realized vol
├── portfolio.py         holdings & flow-adjusted returns over time
├── risk.py              Sharpe, Sortino, max DD, vol, beta
├── sizing.py            Kelly, vol-target weights
├── options/bs.py        Black-Scholes price / greeks / IV / delta→strike
├── options/backtest.py  covered call & vertical spread engines
├── report.py            charts + metrics tables
└── cli.py               `quantfolio risk` / `quantfolio backtest`
```

## Scope (deliberate)

No live trading or brokerage API/OAuth, no real-time streaming, no real
historical options quotes, no advice generation — descriptive analytics only.

## Roadmap

- Monte Carlo portfolio simulation (GBM / bootstrap resampling)
- Correlation & diversification analysis
- Streamlit front-end (free tier: Streamlit Community Cloud)

[Bullflow]: # "real-time options flow alerts via SSE to Discord/Telegram"
