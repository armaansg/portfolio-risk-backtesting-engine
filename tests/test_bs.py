"""Black-Scholes tests: known values, parity, bounds, IV round-trip."""

import numpy as np
import pytest

from quantfolio.options.bs import bs_greeks, bs_price, implied_vol, strike_for_delta

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.20


def test_known_value_call():
    # Standard textbook case: S=K=100, T=1, r=5%, sigma=20% -> C ≈ 10.4506
    assert bs_price(S, K, T, R, SIG, "call") == pytest.approx(10.4506, abs=1e-3)


def test_known_value_put():
    assert bs_price(S, K, T, R, SIG, "put") == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity():
    for k in (80, 100, 125):
        c = bs_price(S, k, T, R, SIG, "call")
        p = bs_price(S, k, T, R, SIG, "put")
        assert c - p == pytest.approx(S - k * np.exp(-R * T), abs=1e-9)


def test_put_call_parity_with_dividends():
    q = 0.02
    c = bs_price(S, K, T, R, SIG, "call", q=q)
    p = bs_price(S, K, T, R, SIG, "put", q=q)
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-R * T), abs=1e-9)


def test_expiry_is_intrinsic():
    assert bs_price(110, 100, 0.0, R, SIG, "call") == pytest.approx(10.0)
    assert bs_price(90, 100, 0.0, R, SIG, "put") == pytest.approx(10.0)
    assert bs_price(110, 100, 0.0, R, SIG, "put") == 0.0


def test_zero_vol_is_intrinsic_at_expiry_limit():
    assert bs_price(110, 100, 0.5, R, 0.0, "call") == pytest.approx(10.0)


def test_vectorized():
    strikes = np.array([90.0, 100.0, 110.0])
    prices = bs_price(S, strikes, T, R, SIG, "call")
    assert prices.shape == (3,)
    assert np.all(np.diff(prices) < 0)  # call price decreasing in strike


def test_greeks_signs_and_ranges():
    g = bs_greeks(S, K, T, R, SIG, "call")
    assert 0 < g["delta"] < 1
    assert g["gamma"] > 0 and g["vega"] > 0 and g["theta"] < 0
    gp = bs_greeks(S, K, T, R, SIG, "put")
    assert -1 < gp["delta"] < 0
    assert gp["gamma"] == pytest.approx(g["gamma"])  # gamma same for c/p


def test_delta_finite_difference():
    h = 1e-4
    num = (bs_price(S + h, K, T, R, SIG, "call") - bs_price(S - h, K, T, R, SIG, "call")) / (2 * h)
    assert bs_greeks(S, K, T, R, SIG, "call")["delta"] == pytest.approx(num, abs=1e-6)


def test_implied_vol_round_trip():
    for sig in (0.1, 0.25, 0.6):
        price = bs_price(S, 105, 0.5, R, sig, "put")
        assert implied_vol(price, S, 105, 0.5, R, "put") == pytest.approx(sig, abs=1e-6)


def test_strike_for_delta_round_trip():
    k = strike_for_delta(0.30, S, 0.25, R, SIG, "call")
    assert k > S  # 30-delta call is OTM
    assert bs_greeks(S, k, 0.25, R, SIG, "call")["delta"] == pytest.approx(0.30, abs=1e-6)
    kp = strike_for_delta(-0.30, S, 0.25, R, SIG, "put")
    assert kp < S
    assert bs_greeks(S, kp, 0.25, R, SIG, "put")["delta"] == pytest.approx(-0.30, abs=1e-6)


def test_invalid_kind_raises():
    with pytest.raises(ValueError):
        bs_price(S, K, T, R, SIG, "straddle")
