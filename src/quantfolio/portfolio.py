"""Build daily holdings and portfolio value/returns from transactions."""

from __future__ import annotations

import pandas as pd

from quantfolio.data.prices import get_prices


def holdings_over_time(tx: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily share counts per equity symbol (forward-filled cumulative sums)."""
    eq = tx[tx["asset_type"] == "equity"]
    if eq.empty:
        raise ValueError("no equity transactions found")
    daily = (
        eq.groupby([eq["date"].dt.normalize(), "symbol"])["quantity"].sum()
        .unstack(fill_value=0.0)
        .cumsum()
    )
    return daily.reindex(index.union(daily.index)).ffill().fillna(0.0).reindex(index).ffill().fillna(0.0)


def portfolio_history(tx: pd.DataFrame, start: str | None = None,
                      end: str | None = None) -> pd.DataFrame:
    """Daily portfolio market value, cash flows, and returns.

    Returns a DataFrame with columns:
        value      — market value of equity holdings
        flow       — external cash invested that day (buys - sells, incl. fees)
        ret        — daily flow-adjusted return: (V_t - V_{t-1} - flow_t) / V_{t-1}

    Flow adjustment means deposits/purchases don't count as performance.
    """
    eq = tx[tx["asset_type"] == "equity"]
    start_ts = pd.Timestamp(start) if start else eq["date"].min()
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()

    symbols = sorted(eq["symbol"].unique())
    prices = get_prices(symbols, start=str(start_ts.date()), end=str(end_ts.date()))
    holdings = holdings_over_time(tx, prices.index)

    value = (holdings * prices).sum(axis=1)
    # External flow: cash spent on equity trades that day (negative amount = buy)
    flows = (
        eq.groupby(eq["date"].dt.normalize())["amount"].sum()
        .reindex(prices.index, fill_value=0.0)
        .mul(-1.0)  # cash out of pocket -> positive inflow to the portfolio
    )
    prev = value.shift(1)
    ret = ((value - prev - flows) / prev).where(prev > 0)

    out = pd.DataFrame({"value": value, "flow": flows, "ret": ret})
    return out.dropna(subset=["value"])
