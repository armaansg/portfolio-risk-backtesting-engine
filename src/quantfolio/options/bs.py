"""Black-Scholes pricing, greeks, and implied volatility.

Vectorized over numpy arrays; scalars work too. Rates and dividend yields are
continuously compounded, time is in years, vol is annualized.

This is the pricing kernel used to price options *synthetically* in the
backtester, since free historical options-chain data does not exist. The
volatility input there is realized (historical) vol, optionally scaled by a
premium factor to approximate the usual IV > RV spread — a disclosed
limitation of the whole project.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

_EPS = 1e-12


def _d1_d2(s, k, t, r, sigma, q):
    sig_sqrt_t = sigma * np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * sigma**2) * t) / sig_sqrt_t
    d2 = d1 - sig_sqrt_t
    return d1, d2


def bs_price(s, k, t, r, sigma, kind: str = "call", q: float = 0.0):
    """Black-Scholes price of a European option.

    Parameters
    ----------
    s, k : spot and strike
    t : time to expiry in years
    r : risk-free rate (cont. comp.)
    sigma : annualized volatility
    kind : "call" or "put"
    q : continuous dividend yield
    """
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    s, k, t, sigma = (np.asarray(x, dtype=float) for x in (s, k, t, sigma))

    # At/past expiry or zero vol: intrinsic value (discounted forward intrinsic
    # for the zero-vol case collapses to plain intrinsic at t=0).
    t = np.maximum(t, 0.0)
    expired = (t <= _EPS) | (sigma <= _EPS)
    t_safe = np.where(expired, 1.0, t)
    sigma_safe = np.where(expired, 1.0, sigma)

    d1, d2 = _d1_d2(s, k, t_safe, r, sigma_safe, q)
    if kind == "call":
        live = s * np.exp(-q * t_safe) * norm.cdf(d1) - k * np.exp(-r * t_safe) * norm.cdf(d2)
        intrinsic = np.maximum(s - k, 0.0)
    else:
        live = k * np.exp(-r * t_safe) * norm.cdf(-d2) - s * np.exp(-q * t_safe) * norm.cdf(-d1)
        intrinsic = np.maximum(k - s, 0.0)

    out = np.where(expired, intrinsic, live)
    return float(out) if out.ndim == 0 else out


def bs_greeks(s, k, t, r, sigma, kind: str = "call", q: float = 0.0) -> dict:
    """Delta, gamma, vega, theta (per year), rho. Vectorized like bs_price."""
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    s, k, t, sigma = (np.asarray(x, dtype=float) for x in (s, k, t, sigma))
    t = np.maximum(t, _EPS)
    d1, d2 = _d1_d2(s, k, t, r, sigma, q)
    disc_q = np.exp(-q * t)
    disc_r = np.exp(-r * t)
    pdf_d1 = norm.pdf(d1)

    gamma = disc_q * pdf_d1 / (s * sigma * np.sqrt(t))
    vega = s * disc_q * pdf_d1 * np.sqrt(t)  # per 1.00 of vol (not per %)

    if kind == "call":
        delta = disc_q * norm.cdf(d1)
        theta = (
            -s * disc_q * pdf_d1 * sigma / (2 * np.sqrt(t))
            - r * k * disc_r * norm.cdf(d2)
            + q * s * disc_q * norm.cdf(d1)
        )
        rho = k * t * disc_r * norm.cdf(d2)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = (
            -s * disc_q * pdf_d1 * sigma / (2 * np.sqrt(t))
            + r * k * disc_r * norm.cdf(-d2)
            - q * s * disc_q * norm.cdf(-d1)
        )
        rho = -k * t * disc_r * norm.cdf(-d2)

    to_out = (lambda x: float(x) if np.ndim(x) == 0 else x)
    return {g: to_out(v) for g, v in
            zip(("delta", "gamma", "vega", "theta", "rho"), (delta, gamma, vega, theta, rho))}


def implied_vol(price: float, s: float, k: float, t: float, r: float,
                kind: str = "call", q: float = 0.0,
                lo: float = 1e-4, hi: float = 5.0) -> float:
    """Implied volatility via Brent's method. Returns nan if price is outside
    the no-arbitrage bounds implied by [lo, hi]."""
    if t <= 0:
        return float("nan")
    f = lambda sigma: bs_price(s, k, t, r, sigma, kind, q) - price
    try:
        return float(brentq(f, lo, hi, xtol=1e-8))
    except ValueError:
        return float("nan")


def strike_for_delta(target_delta: float, s: float, t: float, r: float,
                     sigma: float, kind: str = "call", q: float = 0.0) -> float:
    """Invert delta -> strike (used to pick e.g. a 30-delta call).

    target_delta is signed like the greek: calls in (0, 1), puts in (-1, 0).
    """
    disc_q = np.exp(-q * t)
    if kind == "call":
        if not 0 < target_delta < disc_q:
            raise ValueError(f"call delta must be in (0, {disc_q:.4f})")
        d1 = norm.ppf(target_delta / disc_q)
    else:
        if not -disc_q < target_delta < 0:
            raise ValueError(f"put delta must be in ({-disc_q:.4f}, 0)")
        d1 = -norm.ppf(-target_delta / disc_q)
    return float(s * np.exp(-(d1 * sigma * np.sqrt(t) - (r - q + 0.5 * sigma**2) * t)))
