"""Heston (1993) stochastic volatility: pricing, simulation and calibration.

Black-Scholes assumes one constant volatility, yet the market shows a smile. Heston
lets the variance v itself be random, pulled back to a long-run level::

    dS / S = (r - q) dt + sqrt(v) dW1
    dv     = kappa * (theta - v) dt + xi * sqrt(v) dW2,     corr(dW1, dW2) = rho

A negative rho makes volatility rise when the price falls, which creates the equity
skew; xi (the vol of vol) fattens both tails and creates curvature.

The density of S has no closed form but its characteristic function does, so a price is
one numerical integral. Everything is written on the forward F, so rates and dividends
only enter through F and the discount factor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import least_squares
from scipy.special import expm1, log1p, ndtr

from .black_scholes import (
    FloatArray,
    black_implied_vol,
    black_price,
    option_sign,
)
from .monte_carlo import MCResult, estimate_mean

PARAM_NAMES = ("kappa", "theta", "xi", "rho", "v0")

# Default calibration box, wide enough for equity indices. Order as PARAM_NAMES.
DEFAULT_BOUNDS = {
    "kappa": (0.05, 20.0),
    "theta": (1e-4, 1.0),
    "xi": (0.01, 5.0),
    "rho": (-0.99, 0.99),
    "v0": (1e-4, 1.0),
}

# Gauss-Legendre nodes on [0, 1] for the pricing integral, computed once. 1024 is far more than
# a mild smile needs, but a large xi makes the integrand oscillate for a long time.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(1024)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS


@dataclass(frozen=True)
class HestonParams:
    """Parameters of the Heston model.

    Attributes:
        kappa: speed of mean reversion per year. ln(2) / kappa is the half-life.
        theta: long-run variance (0.04 means a 20% volatility).
        xi: volatility of the variance ("vol of vol").
        rho: correlation between the price and its variance.
        v0: variance today.
    """

    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float

    def __post_init__(self) -> None:
        if not min(self.kappa, self.theta, self.xi, self.v0) > 0:
            raise ValueError("kappa, theta, xi and v0 must be strictly positive")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must be strictly between -1 and 1")

    @property
    def feller(self) -> bool:
        """True if 2 * kappa * theta >= xi^2, i.e. the variance never touches zero.

        Fits to equity indices usually violate it. The prices stay correct; only the
        simulation of the variance becomes delicate near zero.
        """
        return 2.0 * self.kappa * self.theta >= self.xi**2

    def expected_variance(self, maturity: float) -> float:
        """Expected total variance, the integral of E[v_t] from 0 to ``maturity``."""
        decay = -np.expm1(-self.kappa * maturity) / self.kappa
        return float(self.theta * maturity + (self.v0 - self.theta) * decay)


def heston_characteristic_function(
    u: ArrayLike, params: HestonParams, maturity: float
) -> np.ndarray:
    """E[exp(i * u * ln(S_T / F))] for real or complex u.

    Heston's original formula contains a complex logarithm that jumps from one branch to
    another at long maturities and silently ruins prices. The equivalent form of Albrecher,
    Mayer, Schoutens & Tistaert (2007), "The little Heston trap", does not::

        b = kappa - rho * xi * i * u
        d = sqrt(b^2 + xi^2 * (u^2 + i * u))
        g = (b - d) / (b + d)
        C = kappa * theta / xi^2 * ((b - d) * T - 2 * ln((1 - g * exp(-dT)) / (1 - g)))
        D = (b - d) / xi^2 * (1 - exp(-dT)) / (1 - g * exp(-dT))
        phi = exp(C + D * v0)

    We compute (b - d) / xi^2 as -(u^2 + i * u) / (b + d), the same number, because for a
    small xi the difference b - d cancels and 0/0 noise would replace the Black-Scholes limit.
    """
    u = np.asarray(u, dtype=complex)
    kappa, xi = params.kappa, params.xi
    a = u * u + 1j * u
    b = kappa - params.rho * xi * 1j * u
    d = np.sqrt(b * b + xi**2 * a)
    slope = -a / (b + d)  # (b - d) / xi^2
    g = xi**2 * slope / (b + d)
    # scipy versions on purpose: numpy.log1p loses its precision for complex input.
    one_minus_exp = -expm1(-d * maturity)
    log_term = log1p(g * one_minus_exp / (1.0 - g)) / xi**2
    big_c = kappa * params.theta * (slope * maturity - 2.0 * log_term)
    big_d = slope * one_minus_exp / (1.0 - g * (1.0 - one_minus_exp))
    return np.exp(big_c + big_d * params.v0)


def _otm_values(params: HestonParams, log_moneyness: FloatArray, maturity: float) -> FloatArray:
    """Undiscounted OTM prices divided by sqrt(F * K), for x = ln(F / K) at one maturity.

    Lewis (2001) writes the call as a single integral along the line u - i/2::

        C / D = F - sqrt(F K) / pi * integral_0^inf Re[exp(i u x) * phi(u - i/2)] / (u^2 + 1/4) du

    We only integrate the *difference* with a Black-Scholes model of the same expected
    variance, whose price is known exactly (a control variate, as in Andersen & Piterbarg,
    2010). The integrand is then small and the wings stay accurate.
    """
    total_variance = params.expected_variance(maturity)

    def difference(u: FloatArray) -> np.ndarray:
        gaussian = np.exp(-0.5 * total_variance * (u**2 + 0.25))
        return gaussian - heston_characteristic_function(u - 0.5j, params, maturity)

    # Where to stop: phi decays at a rate that depends on the parameters and the maturity
    # (much slower for short maturities), so look for the point where nothing is left.
    probe = np.geomspace(1.0, 1e6, 80)
    size = np.abs(difference(probe)) / (probe**2 + 0.25)
    alive = np.flatnonzero(size > 1e-13)
    upper = probe[min(alive[-1] + 1, len(probe) - 1)] if len(alive) else probe[0]

    # u = scale * (exp(L * s) - 1) is dense where the integrand is large, u of order 1 / vol,
    # and still reaches `upper`, which can be thousands of times further when xi is large.
    scale = 1.0 / np.sqrt(total_variance)
    length = np.log1p(upper / scale)
    u = scale * np.expm1(length * _NODES)
    weights = length * (u + scale) * _WEIGHTS / (u**2 + 0.25)
    # The characteristic function does not depend on the strike: one evaluation of it
    # serves the whole smile, and each strike is just a matrix-vector product.
    waves = np.exp(1j * np.outer(log_moneyness, u))
    correction = (waves @ (weights * difference(u))).real / np.pi

    half = np.exp(0.5 * log_moneyness)
    kind = np.where(log_moneyness < 0, "call", "put")
    base = black_price(half, 1.0 / half, 1.0, np.sqrt(total_variance), 1.0, kind)
    # The same correction applies to calls and puts, because parity holds in both models.
    return np.maximum(base + correction, 0.0)


def heston_price(
    params: HestonParams,
    forward: ArrayLike,
    strike: ArrayLike,
    maturity: ArrayLike,
    discount: ArrayLike = 1.0,
    kind: ArrayLike = "call",
) -> FloatArray:
    """European option price in the Heston model (semi-analytic).

    Inputs broadcast. The cost is driven by the number of *distinct maturities*, not by the
    number of strikes, so pass a whole option chain in one call.

    Args:
        params: model parameters.
        forward: forward price for each maturity, S * exp((r - q) * T).
        strike: strike prices.
        maturity: times to expiry in years.
        discount: discount factor exp(-r * T).
        kind: "call" or "put", or an array.

    Returns:
        Prices. The absolute error is around 1e-12 of the forward for usual parameters and
        stays below 1e-7 for xi up to 4. It degrades (to about 1e-4 of the forward) only when
        xi^2 is huge next to the variance itself, e.g. xi = 5 with v0 = 0.0001.
    """
    f, k, t, df = (np.asarray(a, dtype=float) for a in (forward, strike, maturity, discount))
    for name, value in (("forward", f), ("strike", k), ("maturity", t), ("discount", df)):
        if not np.all(value > 0):
            raise ValueError(f"{name} must be strictly positive")
    f, k, t, df, sign = np.broadcast_arrays(f, k, t, df, option_sign(kind))

    x = np.log(f / k)
    time_value = np.empty(x.shape)
    for one_maturity in np.unique(t):
        rows = t == one_maturity
        time_value[rows] = _otm_values(params, x[rows], float(one_maturity))
    intrinsic = np.maximum(sign * (f - k), 0.0)
    return (df * (intrinsic + np.sqrt(f * k) * time_value))[()]


def heston_implied_vol(
    params: HestonParams, forward: ArrayLike, strike: ArrayLike, maturity: ArrayLike
) -> FloatArray:
    """Black-Scholes implied volatility of Heston prices: the model's smile.

    NaN where the option is worth less than the integration error (extreme wings).
    """
    f, k = np.asarray(forward, dtype=float), np.asarray(strike, dtype=float)
    # Out-of-the-money options carry no intrinsic value, hence the most precise inversion.
    kind = np.where(k >= f, "call", "put")
    price = heston_price(params, f, k, maturity, 1.0, kind)
    price = np.where(price > 1e-11 * f, price, np.nan)
    return black_implied_vol(price, f, k, maturity, 1.0, kind)


def simulate_heston(
    params: HestonParams,
    spot: float,
    maturity: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
    n_steps: int = 100,
    n_paths: int = 10_000,
    rng: np.random.Generator | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Simulate price and variance with the QE-M scheme of Andersen (2008).

    A plain Euler step can push the variance below zero. The quadratic-exponential scheme
    draws the next variance from a simple law with the *exact* conditional mean and
    variance: a squared normal when v is large, and a mass at zero plus an exponential
    tail when v is small. The martingale correction ("-M") then makes the simulated
    forward exact on average for any step size.

    Returns:
        (prices, variances), each of shape (n_steps + 1, n_paths). Row 0 is today.
        The memory is 16 * n_steps * n_paths bytes.
    """
    if min(spot, maturity) <= 0 or min(n_steps, n_paths) < 1:
        raise ValueError("spot, maturity, n_steps and n_paths must be positive")
    rng = np.random.default_rng() if rng is None else rng
    kappa, theta, xi, rho = params.kappa, params.theta, params.xi, params.rho
    dt = maturity / n_steps
    decay = np.exp(-kappa * dt)

    # Weights of v_t and v_{t+dt} in the log price step (central discretisation).
    k_common = 0.5 * dt * (kappa * rho / xi - 0.5)
    k1, k2 = k_common - rho / xi, k_common + rho / xi
    k3 = 0.5 * dt * (1.0 - rho**2)  # weight of both variances in the independent noise
    k0_plain = -rho * kappa * theta * dt / xi
    a_mart = k2 + 0.5 * k3

    log_price = np.zeros((n_steps + 1, n_paths))
    variance = np.empty((n_steps + 1, n_paths))
    variance[0] = params.v0
    for step in range(n_steps):
        v = variance[step]
        z_v, z_s = rng.standard_normal((2, n_paths))

        # Exact mean and variance of v_{t+dt} given v_t (a CIR process).
        mean = theta + (v - theta) * decay
        var = v * xi**2 * decay * (1 - decay) / kappa + theta * xi**2 * (1 - decay) ** 2 / (
            2 * kappa
        )
        psi = var / mean**2
        quadratic = psi <= 1.5  # switching point recommended by Andersen
        v_next = np.empty(n_paths)
        log_moment = np.empty(n_paths)  # ln E[exp(a_mart * v_next)], for the correction

        # Case 1: v_next = a * (b + Z)^2, matched on two moments.
        inv = 2.0 / psi[quadratic]
        b2 = inv - 1.0 + np.sqrt(inv * (inv - 1.0))
        a = mean[quadratic] / (1.0 + b2)
        v_next[quadratic] = a * (np.sqrt(b2) + z_v[quadratic]) ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            shrink = np.where(2.0 * a_mart * a < 1.0, 1.0 - 2.0 * a_mart * a, np.nan)
            log_moment[quadratic] = a_mart * b2 * a / shrink - 0.5 * np.log(shrink)

        # Case 2: zero with probability p, else exponential with rate beta.
        tail = ~quadratic
        p = (psi[tail] - 1.0) / (psi[tail] + 1.0)
        beta = (1.0 - p) / mean[tail]
        survival = ndtr(-z_v[tail])  # uniform on (0, 1), built from the same normal
        v_next[tail] = np.maximum(np.log((1.0 - p) / survival), 0.0) / beta
        with np.errstate(invalid="ignore", divide="ignore"):
            moment = np.where(a_mart < beta, p + beta * (1.0 - p) / (beta - a_mart), np.nan)
            log_moment[tail] = np.log(moment)

        k0 = -log_moment - (k1 + 0.5 * k3) * v
        # The moment can be infinite for rho > 0 and a coarse step: use the plain drift there.
        k0 = np.where(np.isfinite(k0), k0, k0_plain)
        log_price[step + 1] = (
            log_price[step] + k0 + k1 * v + k2 * v_next + np.sqrt(k3 * (v + v_next)) * z_s
        )
        variance[step + 1] = v_next

    drift = (rate - dividend_yield) * dt * np.arange(n_steps + 1)
    return spot * np.exp(log_price + drift[:, None]), variance


def heston_mc_price(
    params: HestonParams,
    forward: float,
    strike: float,
    maturity: float,
    discount: float = 1.0,
    kind: str = "call",
    n_steps: int = 100,
    n_paths: int = 50_000,
    rng: np.random.Generator | None = None,
) -> MCResult:
    """European price by simulation, an independent check of ``heston_price``.

    The terminal price is used as a control variate: its mean is the forward.
    """
    if min(strike, discount) <= 0 or n_paths < 4:
        raise ValueError("strike and discount must be positive and n_paths at least 4")
    sign = float(option_sign(kind))
    prices, _ = simulate_heston(
        params, forward, maturity, n_steps=n_steps, n_paths=n_paths, rng=rng
    )
    payoff = discount * np.maximum(sign * (prices[-1] - strike), 0.0)
    return estimate_mean(payoff, control=discount * prices[-1], control_mean=discount * forward)


@dataclass(frozen=True)
class HestonCalibration:
    """Result of ``calibrate_heston``.

    Attributes:
        params: fitted parameters.
        rmse: root mean squared implied-vol error over all quotes, unweighted, in vol
            points (0.5 means the model vol is typically off by 0.5%, e.g. 20.5% vs 20%).
        fitted: the input quotes plus ``market_iv``, ``model_iv`` and ``error`` (model minus
            market, in vol points), with the input index.
        at_bounds: names of parameters stuck on their bound. If not empty, the optimiser
            wanted to go further: do not interpret those values.
        converged: whether the optimiser reported success.
    """

    params: HestonParams
    rmse: float
    fitted: pd.DataFrame
    at_bounds: tuple[str, ...]
    converged: bool


def _market_vols(quotes: pd.DataFrame) -> FloatArray:
    """Implied vols of the quotes, taken from ``iv`` or inverted from ``price``."""
    if "iv" in quotes:
        return quotes["iv"].to_numpy(dtype=float)
    missing = {"price", "discount", "kind"} - set(quotes.columns)
    if missing:
        raise ValueError(f"quotes need 'iv', or 'price' with 'discount' and 'kind': no {missing}")
    price, forward, strike, maturity, discount = (
        quotes[c].to_numpy(dtype=float)
        for c in ("price", "forward", "strike", "maturity", "discount")
    )
    kind = quotes["kind"].to_numpy(dtype=object)
    return black_implied_vol(price, forward, strike, maturity, discount, kind)


def calibrate_heston(
    quotes: pd.DataFrame,
    bounds: dict[str, tuple[float, float]] | None = None,
    initial: HestonParams | None = None,
) -> HestonCalibration:
    """Find the Heston parameters closest to a set of option quotes.

    Minimises the sum of weight * (model IV - market IV)^2. Volatility errors, not price
    errors: otherwise the expensive long-dated options would decide everything. Two stages:

    1. from a few starting points, minimise (model price - market price) / vega, which is the
       vol error to first order. It is defined everywhere, so it cannot get lost;
    2. from the best one, minimise the exact implied-vol error.

    kappa, theta and xi partly compensate each other (fast reversion with a large vol of vol
    looks like slow reversion with a small one), so very different values can fit almost
    equally well. Trust the smile more than the individual parameters.

    Args:
        quotes: one row per option, with columns

            * ``strike``, ``maturity`` (years), ``forward`` (for that maturity);
            * either ``iv``, the mid implied vol (0.2 = 20%), or all of ``price`` (mid),
              ``discount`` (factor to expiry) and ``kind`` ("call" / "put");
            * ``weight`` (optional): relative importance, e.g. 1 / bid-ask spread in vol squared.

            For real chains use out-of-the-money options only, with forwards from
            ``implied_forward``.
        bounds: overrides of ``DEFAULT_BOUNDS`` for some parameters.
        initial: one starting point, replacing the default ones.

    Raises:
        ValueError: on missing columns, fewer than 5 quotes, invalid values, or a price
            without an implied vol. Filter such quotes first: dropping them silently here
            would hide a data problem.
    """
    missing = {"strike", "maturity", "forward"} - set(quotes.columns)
    if missing:
        raise ValueError(f"quotes are missing columns: {sorted(missing)}")
    if len(quotes) < len(PARAM_NAMES):
        raise ValueError("at least 5 quotes are needed to fit 5 parameters")
    strike, maturity, forward = (
        quotes[c].to_numpy(dtype=float) for c in ("strike", "maturity", "forward")
    )
    market_iv = _market_vols(quotes)
    weight = quotes["weight"].to_numpy(dtype=float) if "weight" in quotes else np.ones(len(quotes))
    if not (np.all(market_iv > 0) and np.all(np.isfinite(market_iv))):
        raise ValueError("every quote needs a positive implied vol (check arbitrage bounds)")
    if not (np.all(weight >= 0) and np.all(np.isfinite(weight)) and weight.sum() > 0):
        raise ValueError("weights must be non-negative, finite and not all zero")
    unknown = set(bounds or {}) - set(PARAM_NAMES)
    if unknown:
        raise ValueError(f"unknown parameters in bounds: {sorted(unknown)}")
    box = DEFAULT_BOUNDS | (bounds or {})
    lower, upper = np.array([box[name] for name in PARAM_NAMES]).T

    root_weight = np.sqrt(weight / weight.mean())
    kind = np.where(strike >= forward, "call", "put")
    market_price = black_price(forward, strike, maturity, market_iv, 1.0, kind)
    total_vol = market_iv * np.sqrt(maturity)
    d1 = np.log(forward / strike) / total_vol + 0.5 * total_vol
    vega = forward * np.sqrt(maturity) * np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)
    # In the far wings vega vanishes and the ratio would explode on a negligible price gap.
    vega = np.maximum(vega, 1e-3 * vega.max())

    def model_price(x: FloatArray) -> FloatArray:
        return heston_price(HestonParams(*x), forward, strike, maturity, 1.0, kind)

    def model_vol(x: FloatArray) -> FloatArray:
        # The floor keeps the vol finite when the model gives a wing no value at all.
        price = np.maximum(model_price(x), 1e-10 * forward)
        return black_implied_vol(price, forward, strike, maturity, 1.0, kind)

    def fit(residuals, start: FloatArray):
        # x_scale: parameters live on different scales (kappa ~ 2, v0 ~ 0.04).
        scale = np.array([1.0, 0.05, 0.5, 0.5, 0.05])
        return least_squares(residuals, start, bounds=(lower, upper), x_scale=scale, max_nfev=100)

    if initial is not None:
        starts = [np.array([getattr(initial, name) for name in PARAM_NAMES])]
    else:
        # The at-the-money vols of the first and last expiry reveal v0 and theta.
        def atm_variance(t: float) -> float:
            rows = np.flatnonzero(maturity == t)
            return float(market_iv[rows[np.argmin(np.abs(np.log(strike / forward)[rows]))]] ** 2)

        v0, theta = atm_variance(maturity.min()), atm_variance(maturity.max())
        starts = [
            np.array([1.5, theta, 0.5, -0.6, v0]),
            np.array([5.0, theta, 1.5, -0.7, v0]),
            np.array([0.5, theta, 0.3, 0.0, v0]),
        ]
    # least_squares wants a start strictly inside the box.
    margin = 1e-3 * (upper - lower)
    first = [
        fit(
            lambda x: root_weight * (model_price(x) - market_price) / vega,
            np.clip(s, lower + margin, upper - margin),
        )
        for s in starts
    ]
    best = min(first, key=lambda r: r.cost)
    # Stage 1 may end exactly on a bound, which least_squares accepts by nudging it inside.
    final = fit(lambda x: root_weight * (model_vol(x) - market_iv), best.x)

    model_iv = model_vol(final.x)
    error = 100.0 * (model_iv - market_iv)
    near_bound = np.minimum(final.x - lower, upper - final.x) <= 1e-4 * (upper - lower)
    return HestonCalibration(
        params=HestonParams(*(float(value) for value in final.x)),
        rmse=float(np.sqrt(np.mean(error**2))),
        fitted=quotes.assign(market_iv=market_iv, model_iv=model_iv, error=error),
        at_bounds=tuple(name for name, hit in zip(PARAM_NAMES, near_bound) if hit),
        converged=bool(final.success),
    )
