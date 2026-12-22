"""Monte Carlo pricing under geometric Brownian motion, with variance reduction.

A price is a discounted expected payoff, so we can average simulated payoffs. The
error shrinks only like 1 / sqrt(n): one more digit costs 100 times more paths.
Two tricks reduce the variance instead (Glasserman, 2003, chapter 4):

* antithetic variates: use each normal draw Z together with -Z. When the payoff is
  monotone in Z the two errors partly cancel.
* control variates: if X is simulated on the same paths and E[X] is known exactly,
  correct the estimate by the error we can *see* on X::

      estimate = mean(Y) - beta * (mean(X) - E[X]),   beta = cov(X, Y) / var(X)

Every function returns an ``MCResult`` whose ``variance_ratio`` says how many times
more plain paths would be needed for the same standard error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .black_scholes import FloatArray, black_price, option_sign


@dataclass(frozen=True)
class MCResult:
    """A Monte Carlo estimate.

    Attributes:
        price: the estimate.
        std_error: standard error of the estimate (one standard deviation).
        variance_ratio: variance of the plain estimator with the same number of paths,
            divided by the variance of this one. 1 = no gain, 10 = ten times fewer paths.
        n_paths: number of simulated paths, antithetic ones included.
    """

    price: float
    std_error: float
    variance_ratio: float
    n_paths: int


def _check_inputs(
    spot: float, strike: float, maturity: float, sigma: float, n_paths: int, antithetic: bool
) -> None:
    if min(spot, strike, maturity, sigma) <= 0:
        raise ValueError("spot, strike, maturity and sigma must be strictly positive")
    if n_paths < 4:
        raise ValueError("n_paths must be at least 4")
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even with antithetic variates")


def _draw_normals(
    rng: np.random.Generator, n_steps: int, n_paths: int, antithetic: bool
) -> FloatArray:
    """Normals of shape (n_steps, n_paths); the second half mirrors the first if antithetic."""
    if not antithetic:
        return rng.standard_normal((n_steps, n_paths))
    half = rng.standard_normal((n_steps, n_paths // 2))
    return np.concatenate([half, -half], axis=1)


def estimate_mean(
    values: FloatArray,
    antithetic: bool = False,
    control: FloatArray | None = None,
    control_mean: float = 0.0,
) -> MCResult:
    """Mean of simulated values with its standard error.

    Args:
        values: one discounted payoff per path.
        antithetic: if True, path i and path i + n/2 are an antithetic pair.
        control: control variate on the same paths, or None.
        control_mean: its exact expectation.
    """
    n_paths = len(values)
    plain_variance = float(np.var(values, ddof=1)) / n_paths

    def pair_means(a: FloatArray) -> FloatArray:
        # The two members of a pair are correlated, so the standard error must be computed
        # on the pair averages, which are independent of each other.
        return a.reshape(2, -1).mean(axis=0) if antithetic else a

    y = pair_means(values)
    if control is not None:
        x = pair_means(control)
        x_centred = x - x.mean()
        x_variance = float(x_centred @ x_centred)
        # beta is estimated on the same paths. The bias is O(1/n), negligible next to
        # the O(1/sqrt(n)) standard error.
        beta = float(x_centred @ y) / x_variance if x_variance > 0 else 0.0
        y = y - beta * (x - control_mean)

    variance = float(np.var(y, ddof=1)) / len(y)
    ratio = plain_variance / variance if variance > 0 else float("nan")
    return MCResult(float(y.mean()), float(np.sqrt(variance)), ratio, n_paths)


def mc_european(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
    kind: str = "call",
    n_paths: int = 100_000,
    antithetic: bool = True,
    control_variate: bool = True,
    rng: np.random.Generator | None = None,
) -> MCResult:
    """European option by simulation of the terminal price.

    The closed form exists, so this is a testing ground for the variance reduction.
    The control variate is the discounted terminal price itself, whose mean is
    spot * exp(-q * T) by no-arbitrage.

    Args:
        spot, strike, maturity, rate, sigma, dividend_yield, kind: as in ``bs_price``.
        n_paths: total number of paths (even when ``antithetic``).
        antithetic: pair each draw Z with -Z.
        control_variate: correct with the discounted terminal price.
        rng: random generator, for reproducible results. None uses fresh randomness.
    """
    _check_inputs(spot, strike, maturity, sigma, n_paths, antithetic)
    sign = float(option_sign(kind))
    rng = np.random.default_rng() if rng is None else rng

    z = _draw_normals(rng, 1, n_paths, antithetic)[0]
    # The log price is exactly normal, so one step to expiry has no discretisation error.
    drift = (rate - dividend_yield - 0.5 * sigma**2) * maturity
    terminal = spot * np.exp(drift + sigma * np.sqrt(maturity) * z)
    discount = np.exp(-rate * maturity)
    payoff = discount * np.maximum(sign * (terminal - strike), 0.0)
    return estimate_mean(
        payoff,
        antithetic,
        control=discount * terminal if control_variate else None,
        control_mean=spot * np.exp(-dividend_yield * maturity),
    )


def geometric_asian_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
    kind: str = "call",
    n_fixings: int = 12,
) -> float:
    """Closed-form Asian option on the *geometric* average (Kemna & Vorst, 1990).

    The average is taken over n equally spaced dates T/n, 2T/n, ..., T. A product of
    lognormals is lognormal, so Black's formula applies with::

        E[ln G]   = ln S + (r - q - sigma^2 / 2) * T * (n + 1) / (2n)
        var[ln G] = sigma^2 * T * (n + 1) * (2n + 1) / (6 n^2)
    """
    if n_fixings < 1:
        raise ValueError("n_fixings must be at least 1")
    n = n_fixings
    mean = np.log(spot) + (rate - dividend_yield - 0.5 * sigma**2) * maturity * (n + 1) / (2 * n)
    variance = sigma**2 * maturity * (n + 1) * (2 * n + 1) / (6 * n**2)
    forward = np.exp(mean + 0.5 * variance)
    discount = np.exp(-rate * maturity)
    # black_price wants an annual vol and a maturity: use total vol over one unit of time.
    return float(black_price(forward, strike, 1.0, np.sqrt(variance), discount, kind))


def mc_asian(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
    kind: str = "call",
    n_fixings: int = 12,
    n_paths: int = 100_000,
    antithetic: bool = True,
    control_variate: bool = True,
    rng: np.random.Generator | None = None,
) -> MCResult:
    """Asian option on the *arithmetic* average of n equally spaced fixings.

    A sum of lognormals has no simple law, so there is no closed form. The geometric
    average moves almost one for one with the arithmetic one and does have a closed form,
    which makes it a spectacular control variate (Kemna & Vorst, 1990): the variance
    typically falls by a factor of hundreds or more.

    Args:
        n_fixings: number of averaging dates T/n, ..., T. The spot today is not included.
        Others: as in ``mc_european``.
    """
    _check_inputs(spot, strike, maturity, sigma, n_paths, antithetic)
    if n_fixings < 1:
        raise ValueError("n_fixings must be at least 1")
    sign = float(option_sign(kind))
    rng = np.random.default_rng() if rng is None else rng

    dt = maturity / n_fixings
    steps = sigma * np.sqrt(dt) * _draw_normals(rng, n_fixings, n_paths, antithetic)
    steps += (rate - dividend_yield - 0.5 * sigma**2) * dt
    log_path = np.log(spot) + np.cumsum(steps, axis=0)

    discount = np.exp(-rate * maturity)
    arithmetic = np.exp(log_path).mean(axis=0)
    payoff = discount * np.maximum(sign * (arithmetic - strike), 0.0)
    if not control_variate:
        return estimate_mean(payoff, antithetic)

    geometric = np.exp(log_path.mean(axis=0))
    control = discount * np.maximum(sign * (geometric - strike), 0.0)
    control_mean = geometric_asian_price(
        spot, strike, maturity, rate, sigma, dividend_yield, kind, n_fixings
    )
    return estimate_mean(payoff, antithetic, control, control_mean)


def longstaff_schwartz_put(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
    n_exercise_dates: int = 50,
    n_paths: int = 100_000,
    degree: int = 3,
    antithetic: bool = True,
    rng: np.random.Generator | None = None,
) -> MCResult:
    """American put by least-squares Monte Carlo (Longstaff & Schwartz, 2001).

    At each exercise date the holder compares exercising now with the expected value
    of continuing. That expectation is unknown, so it is estimated by regressing the
    cash flows actually received later on a polynomial of today's price. Walking
    backwards from expiry gives an exercise rule; its average cash flow is the price.

    Two details of the paper matter:

    * only in-the-money paths enter the regression: elsewhere there is no decision to make;
    * the regression only *decides*. The value carried backwards is the realised cash flow,
      not the fitted one, otherwise regression errors would pile up as an upward bias.

    Example: S = 36, K = 40, r = 6%, sigma = 20%, T = 1 with 50 dates is worth about 4.478
    (finite-difference value in Table 1 of the paper).

    Args:
        n_exercise_dates: equally spaced exercise dates, expiry included. With few dates this
            is a Bermudan option, worth slightly less than the American one.
        degree: degree of the polynomial in S / K.
        Others: as in ``mc_european``.

    Returns:
        An ``MCResult``. The standard error covers the sampling noise of the cash flows only.
        There are also two small biases it does not see: an approximate exercise rule is
        suboptimal (low), and fitting it on the paths it is applied to overfits (high).
    """
    _check_inputs(spot, strike, maturity, sigma, n_paths, antithetic)
    if n_exercise_dates < 1 or degree < 1:
        raise ValueError("n_exercise_dates and degree must be at least 1")
    rng = np.random.default_rng() if rng is None else rng

    dt = maturity / n_exercise_dates
    steps = sigma * np.sqrt(dt) * _draw_normals(rng, n_exercise_dates, n_paths, antithetic)
    steps += (rate - dividend_yield - 0.5 * sigma**2) * dt
    # Prices in units of the strike keep the powers in the regression well scaled.
    paths = spot / strike * np.exp(np.cumsum(steps, axis=0))

    step_discount = np.exp(-rate * dt)
    cash = np.maximum(1.0 - paths[-1], 0.0)
    for prices in paths[-2::-1]:
        cash *= step_discount  # value, at this date, of the later cash flow
        itm = np.flatnonzero(prices < 1.0)
        # With too few points the regression would just interpolate the future.
        if len(itm) <= 10 * (degree + 1):
            continue
        x = prices[itm]
        basis = np.vander(x, degree + 1)
        coefficients = np.linalg.lstsq(basis, cash[itm], rcond=None)[0]
        exercise = 1.0 - x
        stop = exercise > basis @ coefficients
        cash[itm[stop]] = exercise[stop]
    result = estimate_mean(strike * step_discount * cash, antithetic)

    # The holder may also exercise today, which no simulated date covers.
    intrinsic = strike - spot
    if intrinsic > result.price:
        return MCResult(float(intrinsic), 0.0, float("nan"), n_paths)
    return result
