"""Position sizing: Kelly criterion and volatility targeting.

Descriptive outputs only — these report what a formula implies about
historical data, not a recommendation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantfolio.risk import TRADING_DAYS


def kelly_fraction(rets: pd.Series, rf_annual: float = 0.0, cap: float = 1.0) -> float:
    """Continuous Kelly fraction f* = mu_excess / sigma^2 (annualized inputs).

    Full Kelly is notoriously aggressive; callers usually display half-Kelly
    too. Capped at `cap` (and floored at 0 — no leverage/shorting implied).
    """
    rets = rets.dropna()
    mu = rets.mean() * TRADING_DAYS - rf_annual
    var = rets.var() * TRADING_DAYS
    if var <= 0:
        return np.nan
    return float(np.clip(mu / var, 0.0, cap))


def kelly_table(returns: pd.DataFrame, rf_annual: float = 0.0) -> pd.DataFrame:
    """Per-asset full and half Kelly fractions from a returns DataFrame."""
    rows = {}
    for col in returns:
        f = kelly_fraction(returns[col], rf_annual)
        rows[col] = {"kelly": f, "half_kelly": f / 2 if np.isfinite(f) else np.nan}
    return pd.DataFrame(rows).T


def vol_target_weights(returns: pd.DataFrame, target_vol: float = 0.15,
                       window: int = 63) -> pd.DataFrame:
    """Inverse-volatility weights scaled so each sleeve runs at target_vol.

    weight_i = target_vol / realized_vol_i, normalized to sum to 1 each day
    (long-only, no leverage). Returns a daily weights DataFrame.
    """
    vol = returns.rolling(window).std() * np.sqrt(TRADING_DAYS)
    raw = (target_vol / vol).clip(upper=10.0)
    weights = raw.div(raw.sum(axis=1), axis=0)
    return weights.dropna(how="all")
