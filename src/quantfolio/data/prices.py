"""Free daily price history via yfinance, with a local parquet cache.

The cache keeps the tool fast and lets everything run offline after the first
fetch. Cache files live in data/cache/ (gitignored).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_CACHE = Path("data/cache")


def get_prices(tickers: list[str] | str, start: str, end: str | None = None,
               cache_dir: str | Path = DEFAULT_CACHE) -> pd.DataFrame:
    """Adjusted close prices, one column per ticker, business-day index.

    Fetches from yfinance only for tickers/date-ranges missing from the cache.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = sorted({t.upper() for t in tickers})
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    out = {}
    to_fetch = []
    for t in tickers:
        f = cache_dir / f"{t}.parquet"
        if f.exists():
            ser = pd.read_parquet(f)["adj_close"]
            # Cache hit only if it spans the requested range (with slack for
            # non-trading days at the edges).
            if ser.index.min() <= start_ts + pd.Timedelta(days=5) and \
               ser.index.max() >= end_ts - pd.Timedelta(days=5):
                out[t] = ser
                continue
        to_fetch.append(t)

    if to_fetch:
        import yfinance as yf

        raw = yf.download(to_fetch, start=start_ts, end=end_ts + pd.Timedelta(days=1),
                          auto_adjust=True, progress=False)
        closes = raw["Close"]
        if isinstance(closes, pd.Series):  # single ticker comes back flat
            closes = closes.to_frame(to_fetch[0])
        for t in to_fetch:
            if t not in closes or closes[t].dropna().empty:
                raise ValueError(f"no price data returned for {t!r}")
            ser = closes[t].dropna().rename("adj_close")
            ser.index = pd.DatetimeIndex(ser.index).tz_localize(None)
            ser.to_frame().to_parquet(cache_dir / f"{t}.parquet")
            out[t] = ser

    df = pd.DataFrame({t: out[t] for t in tickers}).sort_index()
    return df.loc[(df.index >= start_ts) & (df.index <= end_ts)]


def realized_vol(prices: pd.Series, window: int = 21, ann: int = 252) -> pd.Series:
    """Rolling annualized realized volatility from daily closes."""
    rets = prices.pct_change()
    return rets.rolling(window).std() * (ann ** 0.5)
