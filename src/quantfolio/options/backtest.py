"""Options strategy backtester using synthetic Black-Scholes pricing.

DISCLOSED LIMITATION
--------------------
Free historical options-chain data does not exist, so every option here is
priced with Black-Scholes against real underlying price history, using rolling
realized volatility (optionally scaled by `vol_premium` to mimic the typical
IV > RV spread). Real-world effects this misses: volatility smile/skew,
bid-ask spreads, early exercise, assignment, and IV dynamics around events.
Results are a model-world approximation, useful for comparing strategy
mechanics — not a claim about realized historical P&L.

Strategies
----------
- Covered call: long 100 shares, sell a `target_delta` call every `dte` days,
  hold to expiry, settle cash, re-sell.
- Vertical spread: sell (credit) or buy (debit) a put/call spread on the same
  cadence, defined by short-leg delta and width in strikes.

All P&L is per-share (multiply by 100 for one contract).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantfolio.data.prices import realized_vol
from quantfolio.options.bs import bs_price, strike_for_delta

TRADING_DAYS = 252


@dataclass
class BacktestResult:
    """Daily equity curve plus a per-trade log."""
    equity: pd.Series                 # cumulative P&L per share, indexed by date
    benchmark: pd.Series              # buy-and-hold underlying, same scale
    trades: pd.DataFrame = field(repr=False)
    params: dict = field(default_factory=dict)

    def returns(self, notional: float | None = None) -> pd.Series:
        """Daily returns on strategy value (share basis: notional = entry spot)."""
        base = notional if notional is not None else float(self.benchmark.iloc[0])
        value = base + self.equity
        return value.pct_change().dropna()


def _prep(prices: pd.Series, vol_window: int, vol_premium: float) -> pd.DataFrame:
    df = pd.DataFrame({"spot": prices})
    df["vol"] = realized_vol(prices, window=vol_window) * vol_premium
    return df.dropna()


def covered_call(prices: pd.Series, target_delta: float = 0.30, dte: int = 30,
                 r: float = 0.04, vol_window: int = 21,
                 vol_premium: float = 1.1) -> BacktestResult:
    """Systematic covered call: own the stock, sell ~target_delta calls.

    Each cycle: pick the strike whose BS delta ≈ target_delta at entry vol,
    collect the premium, settle intrinsic at expiry (share position persists;
    assignment is modeled as cash settlement so the share leg stays intact).
    """
    df = _prep(prices, vol_window, vol_premium)
    dates = df.index
    stock_pnl = df["spot"] - df["spot"].iloc[0]

    option_pnl = pd.Series(0.0, index=dates)
    trades = []
    i = 0
    realized = 0.0
    while i < len(dates) - 1:
        entry = dates[i]
        s0, sig = df["spot"].iloc[i], df["vol"].iloc[i]
        expiry_i = min(i + dte, len(dates) - 1)
        t_years = (dates[expiry_i] - entry).days / 365.0
        if t_years <= 0:
            break
        k = strike_for_delta(target_delta, s0, t_years, r, sig, "call")
        premium = bs_price(s0, k, t_years, r, sig, "call")

        # Mark the short call daily until expiry
        for j in range(i, expiry_i + 1):
            t_rem = (dates[expiry_i] - dates[j]).days / 365.0
            mark = bs_price(df["spot"].iloc[j], k, t_rem, r, df["vol"].iloc[j], "call")
            option_pnl.iloc[j] = realized + (premium - mark)

        s_exp = df["spot"].iloc[expiry_i]
        payoff = max(s_exp - k, 0.0)
        realized += premium - payoff
        trades.append({
            "entry": entry, "expiry": dates[expiry_i], "strike": k,
            "entry_spot": s0, "expiry_spot": s_exp, "premium": premium,
            "payoff": payoff, "pnl": premium - payoff, "assigned": payoff > 0,
        })
        i = expiry_i

    equity = (stock_pnl + option_pnl).reindex(dates)
    return BacktestResult(
        equity=equity, benchmark=stock_pnl, trades=pd.DataFrame(trades),
        params={"strategy": "covered_call", "target_delta": target_delta,
                "dte": dte, "r": r, "vol_window": vol_window,
                "vol_premium": vol_premium},
    )


def vertical_spread(prices: pd.Series, kind: str = "put", side: str = "sell",
                    short_delta: float = 0.30, width_pct: float = 0.05,
                    dte: int = 30, r: float = 0.04, vol_window: int = 21,
                    vol_premium: float = 1.1) -> BacktestResult:
    """Systematic vertical spread, rolled at expiry.

    kind : "put" or "call" — option type of both legs
    side : "sell" (credit — short the leg nearer the money) or "buy" (debit)
    short_delta : abs(delta) of the nearer-the-money leg at entry
    width_pct : distance between strikes as a fraction of spot
    """
    if kind not in ("put", "call") or side not in ("buy", "sell"):
        raise ValueError("kind must be put/call, side must be buy/sell")
    df = _prep(prices, vol_window, vol_premium)
    dates = df.index
    sign = 1.0 if side == "sell" else -1.0  # credit collected vs debit paid

    pnl = pd.Series(0.0, index=dates)
    trades = []
    i, realized = 0, 0.0
    while i < len(dates) - 1:
        entry = dates[i]
        s0, sig = df["spot"].iloc[i], df["vol"].iloc[i]
        expiry_i = min(i + dte, len(dates) - 1)
        t_years = (dates[expiry_i] - entry).days / 365.0
        if t_years <= 0:
            break
        delta_signed = -short_delta if kind == "put" else short_delta
        k_near = strike_for_delta(delta_signed, s0, t_years, r, sig, kind)
        k_far = k_near - s0 * width_pct if kind == "put" else k_near + s0 * width_pct

        def spread_val(s, t, v):
            near = bs_price(s, k_near, t, r, v, kind)
            far = bs_price(s, k_far, t, r, v, kind)
            return near - far  # always positive: near strike is nearer the money

        entry_val = spread_val(s0, t_years, sig)
        for j in range(i, expiry_i + 1):
            t_rem = (dates[expiry_i] - dates[j]).days / 365.0
            mark = spread_val(df["spot"].iloc[j], t_rem, df["vol"].iloc[j])
            pnl.iloc[j] = realized + sign * (entry_val - mark)

        s_exp = df["spot"].iloc[expiry_i]
        exit_val = spread_val(s_exp, 0.0, sig)
        trade_pnl = sign * (entry_val - exit_val)
        realized += trade_pnl
        trades.append({
            "entry": entry, "expiry": dates[expiry_i],
            "k_near": k_near, "k_far": k_far,
            "entry_spot": s0, "expiry_spot": s_exp,
            "entry_value": entry_val, "exit_value": exit_val, "pnl": trade_pnl,
        })
        i = expiry_i

    stock_pnl = df["spot"] - df["spot"].iloc[0]
    return BacktestResult(
        equity=pnl.reindex(dates), benchmark=stock_pnl,
        trades=pd.DataFrame(trades),
        params={"strategy": f"{side}_{kind}_spread", "short_delta": short_delta,
                "width_pct": width_pct, "dte": dte, "r": r,
                "vol_window": vol_window, "vol_premium": vol_premium},
    )
