"""Portfolio risk metrics from a daily returns series.

Conventions: returns are simple daily returns; annualization uses 252 trading
days; the risk-free rate is an annualized figure converted to daily.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _daily_rf(rf_annual: float) -> float:
    return (1 + rf_annual) ** (1 / TRADING_DAYS) - 1


def annualized_return(rets: pd.Series) -> float:
    rets = rets.dropna()
    if rets.empty:
        return np.nan
    total = (1 + rets).prod()
    return total ** (TRADING_DAYS / len(rets)) - 1


def annualized_vol(rets: pd.Series) -> float:
    return float(rets.dropna().std() * np.sqrt(TRADING_DAYS))


def sharpe(rets: pd.Series, rf_annual: float = 0.0) -> float:
    ex = rets.dropna() - _daily_rf(rf_annual)
    sd = ex.std()
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def sortino(rets: pd.Series, rf_annual: float = 0.0) -> float:
    """Sortino ratio with downside deviation measured below the daily RF."""
    ex = rets.dropna() - _daily_rf(rf_annual)
    downside = np.sqrt((np.minimum(ex, 0.0) ** 2).mean())
    return float(ex.mean() / downside * np.sqrt(TRADING_DAYS)) if downside > 0 else np.nan


def max_drawdown(rets: pd.Series) -> float:
    """Maximum peak-to-trough drawdown of the cumulative return curve (negative)."""
    curve = (1 + rets.dropna()).cumprod()
    return float((curve / curve.cummax() - 1).min())


def drawdown_series(rets: pd.Series) -> pd.Series:
    curve = (1 + rets.dropna()).cumprod()
    return curve / curve.cummax() - 1


def beta(rets: pd.Series, bench_rets: pd.Series) -> float:
    """OLS beta vs a benchmark returns series (aligned on dates)."""
    df = pd.concat({"p": rets, "b": bench_rets}, axis=1).dropna()
    if len(df) < 20:
        return np.nan
    var_b = df["b"].var()
    return float(df["p"].cov(df["b"]) / var_b) if var_b > 0 else np.nan


def summary(rets: pd.Series, bench_rets: pd.Series | None = None,
            rf_annual: float = 0.0) -> pd.Series:
    """One-stop metrics table for a daily returns series."""
    out = {
        "Annualized return": annualized_return(rets),
        "Annualized volatility": annualized_vol(rets),
        "Sharpe ratio": sharpe(rets, rf_annual),
        "Sortino ratio": sortino(rets, rf_annual),
        "Max drawdown": max_drawdown(rets),
    }
    if bench_rets is not None:
        out["Beta vs benchmark"] = beta(rets, bench_rets)
        out["Correlation vs benchmark"] = float(
            pd.concat({"p": rets, "b": bench_rets}, axis=1).dropna().corr().iloc[0, 1]
        )
    return pd.Series(out)
