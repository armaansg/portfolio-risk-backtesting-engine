"""Backtester tests on synthetic price paths (no network)."""

import numpy as np
import pandas as pd
import pytest

from quantfolio.options.backtest import covered_call, vertical_spread


def _path(mu=0.0, sigma=0.15, n=400, s0=100.0, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    rets = rng.normal(mu / 252, sigma / np.sqrt(252), n)
    return pd.Series(s0 * np.exp(np.cumsum(rets)), index=idx, name="SYN")


def test_covered_call_runs_and_trades():
    res = covered_call(_path())
    assert len(res.trades) >= 10
    assert res.equity.notna().all()
    assert set(res.trades.columns) >= {"entry", "expiry", "strike", "premium", "pnl"}


def test_covered_call_underperforms_in_strong_rally():
    # In a big rally, sold calls cap upside: covered call should trail buy&hold.
    res = covered_call(_path(mu=0.60, sigma=0.10, seed=1))
    assert res.equity.iloc[-1] < res.benchmark.iloc[-1]


def test_covered_call_beats_in_flat_market():
    # Flat/low-drift market: collected premium should add to a flat stock leg.
    res = covered_call(_path(mu=0.0, sigma=0.15, seed=2))
    assert res.equity.iloc[-1] > res.benchmark.iloc[-1]


def test_covered_call_strikes_above_entry_spot():
    res = covered_call(_path(), target_delta=0.30)
    assert (res.trades["strike"] > res.trades["entry_spot"]).all()


def test_put_credit_spread_max_loss_bounded():
    # Credit spread P&L per trade is bounded: max loss = width - credit
    res = vertical_spread(_path(mu=-0.3, sigma=0.3, seed=3), kind="put",
                          side="sell", width_pct=0.05)
    t = res.trades
    width = t["k_near"] - t["k_far"]
    assert (t["pnl"] >= -(width - (t["entry_value"] - 0)) - 1e-6).all()
    assert (t["pnl"] <= t["entry_value"] + 1e-9).all()  # max gain = credit


def test_debit_spread_pnl_mirror_of_credit():
    p = _path(seed=4)
    sell = vertical_spread(p, kind="call", side="sell")
    buy = vertical_spread(p, kind="call", side="buy")
    assert np.allclose(sell.trades["pnl"].values, -buy.trades["pnl"].values)


def test_spread_strikes_ordered():
    res = vertical_spread(_path(seed=5), kind="put", side="sell")
    assert (res.trades["k_near"] > res.trades["k_far"]).all()
    res_c = vertical_spread(_path(seed=5), kind="call", side="buy")
    assert (res_c.trades["k_near"] < res_c.trades["k_far"]).all()


def test_invalid_args_raise():
    with pytest.raises(ValueError):
        vertical_spread(_path(), kind="strangle")
    with pytest.raises(ValueError):
        vertical_spread(_path(), side="hold")


def test_equity_continuous_across_rolls():
    # No jumps at roll dates beyond one day's mark-to-market move.
    res = covered_call(_path(seed=6))
    day_moves = res.equity.diff().abs().dropna()
    spot_moves = _path(seed=6).diff().abs().reindex(day_moves.index)
    # option leg shouldn't move more than ~spot move + generous slack
    assert (day_moves <= spot_moves + 5.0).all()
