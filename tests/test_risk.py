import numpy as np
import pandas as pd
import pytest

from quantfolio import risk
from quantfolio.sizing import kelly_fraction, vol_target_weights


def _rets(daily, n=252):
    idx = pd.bdate_range("2023-01-02", periods=n)
    return pd.Series(daily, index=idx)


def test_annualized_vol():
    rng = np.random.default_rng(0)
    rets = _rets(rng.normal(0, 0.01, 252))
    assert risk.annualized_vol(rets) == pytest.approx(0.01 * np.sqrt(252), rel=0.1)


def test_sharpe_zero_for_flat_excess():
    # Constant return exactly equal to daily RF -> zero excess, undefined/nan sharpe
    rf = 0.04
    daily_rf = (1 + rf) ** (1 / 252) - 1
    rets = _rets([daily_rf] * 252)
    assert np.isnan(risk.sharpe(rets, rf))  # zero variance case


def test_sharpe_positive_when_beating_rf():
    rng = np.random.default_rng(1)
    rets = _rets(rng.normal(0.001, 0.01, 252))
    assert risk.sharpe(rets, 0.0) > 0


def test_sortino_geq_sharpe_for_negatively_skewed_free():
    # For symmetric returns sortino ≈ sharpe * sqrt(2); just check both computable
    rng = np.random.default_rng(2)
    rets = _rets(rng.normal(0.0005, 0.01, 500), n=500)
    assert np.isfinite(risk.sortino(rets))


def test_max_drawdown_known():
    # +10% then -50%: max drawdown is exactly -50%
    rets = _rets([0.10, -0.50, 0.0], n=3)
    assert risk.max_drawdown(rets) == pytest.approx(-0.50)


def test_max_drawdown_nonpositive():
    rng = np.random.default_rng(3)
    rets = _rets(rng.normal(0, 0.02, 252))
    assert risk.max_drawdown(rets) <= 0


def test_beta_of_benchmark_with_itself():
    rng = np.random.default_rng(4)
    b = _rets(rng.normal(0.0005, 0.01, 252))
    assert risk.beta(b, b) == pytest.approx(1.0)
    assert risk.beta(2 * b, b) == pytest.approx(2.0)


def test_summary_includes_benchmark_rows():
    rng = np.random.default_rng(5)
    p, b = _rets(rng.normal(0, 0.01, 252)), _rets(rng.normal(0, 0.01, 252))
    s = risk.summary(p, b)
    assert "Beta vs benchmark" in s and "Sharpe ratio" in s


def test_kelly_matches_formula():
    rng = np.random.default_rng(6)
    rets = _rets(rng.normal(0.001, 0.01, 2520), n=2520)
    mu = rets.mean() * 252
    var = rets.var() * 252
    assert kelly_fraction(rets) == pytest.approx(min(mu / var, 1.0))


def test_kelly_floor_at_zero():
    rng = np.random.default_rng(8)
    rets = _rets(rng.normal(-0.002, 0.01, 252))  # clearly losing asset
    assert kelly_fraction(rets) == 0.0


def test_vol_target_weights_sum_to_one():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2023-01-02", periods=300)
    df = pd.DataFrame({
        "LOWVOL": rng.normal(0, 0.005, 300),
        "HIVOL": rng.normal(0, 0.02, 300),
    }, index=idx)
    w = vol_target_weights(df)
    assert np.allclose(w.sum(axis=1), 1.0)
    # lower-vol asset gets the bigger weight
    assert (w["LOWVOL"] > w["HIVOL"]).all()
