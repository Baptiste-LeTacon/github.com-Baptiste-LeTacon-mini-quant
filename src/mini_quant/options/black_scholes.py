"""Black-Scholes-Merton prices, Greeks and implied volatility.

Under Black & Scholes (1973) and Merton (1973) the asset follows a geometric
Brownian motion with constant volatility and a continuous dividend yield q.
Everything here is written on the forward (Black, 1976), because the forward is
what the option market actually trades around::

    F  = S * exp((r - q) * T)          D = exp(-r * T)
    d1 = ln(F / K) / (sigma * sqrt(T)) + sigma * sqrt(T) / 2
    d2 = d1 - sigma * sqrt(T)
    call = D * (F * N(d1) - K * N(d2))
    put  = D * (K * N(-d2) - F * N(-d1))

All functions broadcast like numpy: pass scalars, or arrays of strikes and
maturities. ``kind`` is "call" or "put", or an array of those words.

Example: S = K = 100, T = 1, r = 5%, sigma = 20%, q = 0 gives a call at 10.4506.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erfcx, ndtr

FloatArray = NDArray[np.float64]

_SQRT_2 = np.sqrt(2.0)
_SQRT_2PI = np.sqrt(2.0 * np.pi)

# Search range for the total volatility sigma * sqrt(T). Above 16 an option is
# worth its upper bound to double precision, so nothing larger is identifiable.
_MIN_TOTAL_VOL = 1e-10
_MAX_TOTAL_VOL = 16.0


@dataclass(frozen=True)
class Greeks:
    """Sensitivities of one option (or an array of options).

    Units are the raw derivatives, not the trader's conventions:

    Attributes:
        delta: dV/dS.
        gamma: d2V/dS2.
        vega: dV/dsigma for a change of 1.00 in volatility (divide by 100 for
            the value of one vol point).
        theta: dV/dt per *year* of calendar time passing (divide by 365 for one day).
        rho: dV/dr for a change of 1.00 in the rate (divide by 10,000 for one bp).
    """

    delta: FloatArray
    gamma: FloatArray
    vega: FloatArray
    theta: FloatArray
    rho: FloatArray


def option_sign(kind: ArrayLike) -> FloatArray:
    """Map "call" to +1 and "put" to -1, so one formula covers both."""
    names = np.asarray(kind)
    is_call = names == "call"
    if not np.all(is_call | (names == "put")):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return np.where(is_call, 1.0, -1.0)


def _check_positive(**values: FloatArray) -> None:
    # Written as "any <= 0" so that NaN passes through and yields a NaN result.
    for name, value in values.items():
        if np.any(value <= 0):
            raise ValueError(f"{name} must be strictly positive")


def _d1_d2(forward: FloatArray, strike: FloatArray, total_vol: FloatArray):
    """d1 and d2, with their limits (+/- infinity, or 0 at the money) at zero vol."""
    log_moneyness = np.log(forward / strike)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            (total_vol == 0) & (log_moneyness == 0), 0.0, np.divide(log_moneyness, total_vol)
        )
    return ratio + 0.5 * total_vol, ratio - 0.5 * total_vol


def black_price(
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    sigma: ArrayLike,
    discount: ArrayLike = 1.0,
    kind: ArrayLike = "call",
) -> FloatArray:
    """European option price from the forward (Black, 1976).

    Args:
        forward: forward price of the asset for this maturity.
        strike: strike price.
        maturity: time to expiry in years. 0 gives the payoff.
        sigma: annual volatility (0.2 = 20%). 0 gives the discounted intrinsic value.
        discount: discount factor to expiry, exp(-r * T).
        kind: "call" or "put".

    Raises:
        ValueError: if forward, strike or discount is not positive, or maturity or
            sigma is negative.
    """
    f, k, t, vol, df = (
        np.asarray(x, dtype=float) for x in (forward, strike, maturity, sigma, discount)
    )
    _check_positive(forward=f, strike=k, discount=df)
    if np.any(t < 0) or np.any(vol < 0):
        raise ValueError("maturity and sigma must be non-negative")
    sign = option_sign(kind)
    d1, d2 = _d1_d2(f, k, vol * np.sqrt(t))
    return df * sign * (f * ndtr(sign * d1) - k * ndtr(sign * d2))


def bs_price(
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    sigma: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
    kind: ArrayLike = "call",
) -> FloatArray:
    """European option price from the spot (Black & Scholes, 1973; Merton, 1973).

    Args:
        spot: current asset price.
        strike: strike price.
        maturity: time to expiry in years.
        rate: continuously compounded risk-free rate per year.
        sigma: annual volatility (0.2 = 20%).
        dividend_yield: continuously compounded dividend yield per year.
        kind: "call" or "put".
    """
    s, t, r, q = (np.asarray(x, dtype=float) for x in (spot, maturity, rate, dividend_yield))
    _check_positive(spot=s)
    return black_price(s * np.exp((r - q) * t), strike, t, sigma, np.exp(-r * t), kind)


def bs_greeks(
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    sigma: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
    kind: ArrayLike = "call",
) -> Greeks:
    """Closed-form delta, gamma, vega, theta and rho. See ``Greeks`` for the units.

    Formula, with s = +1 for a call and -1 for a put, n the normal density::

        delta = s * exp(-qT) * N(s * d1)
        gamma = exp(-qT) * n(d1) / (S * sigma * sqrt(T))
        vega  = S * exp(-qT) * n(d1) * sqrt(T)
        theta = -S * exp(-qT) * n(d1) * sigma / (2 * sqrt(T))
                - s * r * K * exp(-rT) * N(s * d2) + s * q * S * exp(-qT) * N(s * d1)
        rho   = s * K * T * exp(-rT) * N(s * d2)

    Raises:
        ValueError: if maturity or sigma is not strictly positive: at expiry the
            payoff has a kink and the Greeks are not defined at the money.
    """
    s, k, t, r, vol, q = (
        np.asarray(x, dtype=float) for x in (spot, strike, maturity, rate, sigma, dividend_yield)
    )
    _check_positive(spot=s, strike=k, maturity=t, sigma=vol)
    sign = option_sign(kind)
    s, k, t, r, vol, q, sign = np.broadcast_arrays(s, k, t, r, vol, q, sign)

    sqrt_t = np.sqrt(t)
    d1, d2 = _d1_d2(s * np.exp((r - q) * t), k, vol * sqrt_t)
    density = np.exp(-0.5 * d1**2) / _SQRT_2PI
    spot_pv = s * np.exp(-q * t)  # value today of receiving the asset at expiry
    strike_pv = k * np.exp(-r * t)

    delta = sign * np.exp(-q * t) * ndtr(sign * d1)
    gamma = np.exp(-q * t) * density / (s * vol * sqrt_t)
    vega = spot_pv * density * sqrt_t
    rho = sign * t * strike_pv * ndtr(sign * d2)
    theta = (
        -spot_pv * density * vol / (2.0 * sqrt_t)
        - sign * r * strike_pv * ndtr(sign * d2)
        + sign * q * spot_pv * ndtr(sign * d1)
    )
    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def _log_otm_price(x: FloatArray, v: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Log of the normalised out-of-the-money price, and its derivative in v.

    For x = -|ln(F / K)| <= 0 and total vol v, the normalised price is::

        b(v) = exp(x/2) * N(x/v + v/2) - exp(-x/2) * N(x/v - v/2)

    Far out of the money both terms are tiny and nearly equal, so subtracting them
    loses every digit. Both share the factor exp(-(x^2/v^2 + v^2/4) / 2), and the
    scaled function erfcx(z) = exp(z^2) * erfc(z) lets us take it out *before*
    subtracting. (Same idea as Jaeckel, 2015, "Let's Be Rational".)
    """
    h, half_v = x / v, 0.5 * v
    exponent = -0.5 * (h**2 + half_v**2)
    gap = 0.5 * (erfcx(-(h + half_v) / _SQRT_2) - erfcx(-(h - half_v) / _SQRT_2))
    # db/dv = exp(exponent) / sqrt(2 pi), so the exponential cancels in the ratio.
    return exponent + np.log(gap), 1.0 / (_SQRT_2PI * gap)


def black_implied_vol(
    price: ArrayLike,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount: ArrayLike = 1.0,
    kind: ArrayLike = "call",
) -> FloatArray:
    """Volatility that makes ``black_price`` equal to the given price.

    Method: put-call parity turns every quote into its out-of-the-money twin (same
    volatility, no intrinsic value). We then solve on the *log* price, which is close
    to well-behaved even for prices like 1e-50, by Newton steps that fall back to
    bisection whenever they leave the current bracket. It cannot diverge.

    Returns:
        The implied volatility, or NaN when none exists or none can be recovered:

        * the price is outside the no-arbitrage bounds, i.e. not strictly between
          D * max(F - K, 0) and D * F for a call (D * max(K - F, 0) and D * K for a put);
        * the price is on a bound up to rounding error, which happens deep in the money at low
          volatility: the time value, the only part that depends on it, has been rounded away.

    Raises:
        ValueError: if forward, strike, maturity or discount is not positive.
    """
    p, f, k, t, df = (
        np.asarray(a, dtype=float) for a in (price, forward, strike, maturity, discount)
    )
    _check_positive(forward=f, strike=k, maturity=t, discount=df)
    p, f, k, t, df, sign = np.broadcast_arrays(p, f, k, t, df, option_sign(kind))

    undiscounted = p / df
    time_value = undiscounted - np.maximum(sign * (f - k), 0.0)
    x = -np.abs(np.log(f / k))
    target = time_value / np.sqrt(f * k)

    rounding = 4.0 * np.finfo(float).eps * np.maximum(np.abs(undiscounted), np.abs(time_value))
    # An out-of-the-money option is worth less than the smaller of F and K, whatever the vol.
    ok = (time_value > rounding) & (np.minimum(f, k) - time_value > rounding)
    ok &= np.isfinite(x) & np.isfinite(t)
    result = np.full(p.shape, np.nan)
    if not np.any(ok):
        return result[()]

    x, log_target = x[ok], np.log(target[ok])
    low = np.full(x.shape, _MIN_TOTAL_VOL)
    high = np.full(x.shape, _MAX_TOTAL_VOL)
    # Start at the inflection point of the price in v, where Newton is best behaved.
    v = np.clip(np.sqrt(2.0 * np.abs(x)), 0.1, 8.0)
    for _ in range(100):
        # At absurdly small v the log price is -inf (or NaN from inf - inf): too low.
        with np.errstate(all="ignore"):
            log_price, slope = _log_otm_price(x, v)
            error = np.where(np.isfinite(log_price), log_price - log_target, -np.inf)
            low, high = np.where(error < 0, v, low), np.where(error < 0, high, v)
            newton = v - error / slope
            # Test this first: at the solution v is itself an end of the bracket, so the
            # bisection fallback below would throw a perfect answer away.
            converged = np.abs(newton - v) <= 4e-16 * v
        if np.all(converged):
            break
        inside = (newton > low) & (newton < high)
        v = np.where(converged, v, np.where(inside, newton, 0.5 * (low + high)))
    result[ok] = v / np.sqrt(t[ok])
    return result[()]


def implied_vol(
    price: ArrayLike,
    spot: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    rate: ArrayLike,
    dividend_yield: ArrayLike = 0.0,
    kind: ArrayLike = "call",
) -> FloatArray:
    """Implied volatility from the spot. See ``black_implied_vol`` for method and NaN cases."""
    s, t, r, q = (np.asarray(a, dtype=float) for a in (spot, maturity, rate, dividend_yield))
    _check_positive(spot=s)
    return black_implied_vol(price, s * np.exp((r - q) * t), strike, t, np.exp(-r * t), kind)
