"""GARCH(1,1) volatility model (Bollerslev, 1986).

Large moves cluster: a turbulent day is usually followed by other turbulent days. GARCH
captures this with a variance that reacts to the last shock and decays slowly::

    r_t       = mu + e_t,      e_t = sigma_t * z_t,      z_t ~ N(0, 1)
    sigma_t^2 = omega + alpha * e_{t-1}^2 + beta * sigma_{t-1}^2

alpha is the reaction to news and beta the memory. If alpha + beta < 1, the variance
always comes back to its long-run level omega / (1 - alpha - beta).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

PARAMETER_NAMES = ["mu", "omega", "alpha", "beta"]
# Stationarity needs alpha + beta < 1; optimisers only handle closed sets.
MAX_PERSISTENCE = 0.9999
MIN_OBSERVATIONS = 50


@dataclass(frozen=True)
class GarchParams:
    """Parameters of a stationary GARCH(1,1), for returns in decimal units (0.01 = 1%)."""

    mu: float
    omega: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.mu, self.omega, self.alpha, self.beta]).all():
            raise ValueError("GARCH parameters must be finite")
        if self.omega <= 0 or self.alpha < 0 or self.beta < 0:
            raise ValueError("GARCH needs omega > 0, alpha >= 0 and beta >= 0")
        if self.alpha + self.beta >= 1:
            raise ValueError("GARCH needs alpha + beta < 1 to be stationary")

    @property
    def persistence(self) -> float:
        """alpha + beta: fraction of a variance shock left after one period."""
        return self.alpha + self.beta

    @property
    def unconditional_variance(self) -> float:
        """Long-run variance, omega / (1 - alpha - beta)."""
        return self.omega / (1.0 - self.persistence)


@dataclass(frozen=True)
class GarchFit:
    """Result of ``fit_garch``.

    Attributes:
        params: estimated parameters.
        std_errors: robust standard errors, NaN when an estimate sits on a constraint
            (alpha = 0, for example), where the usual theory does not apply.
        log_likelihood: maximised Gaussian log-likelihood.
        conditional_volatility: sigma_t for each date. Given the parameters, sigma_t only
            depends on returns before t; the parameters come from the whole sample.
        standardized_residuals: z_t = (r_t - mu) / sigma_t. If the model is right, they
            have variance 1 and no volatility clusters left.
        next_variance: variance forecast for the first date after the sample.
    """

    params: GarchParams
    std_errors: pd.Series
    log_likelihood: float
    conditional_volatility: pd.Series
    standardized_residuals: pd.Series
    next_variance: float

    def forecast(self, horizon: int = 1) -> pd.Series:
        """Variance forecasts for the next 1, ..., ``horizon`` periods.

        Formula, with V the long-run variance::

            E[sigma_{T+h}^2] = V + (alpha + beta)^(h-1) * (sigma_{T+1}^2 - V)

        Returns are uncorrelated, so the variance of the total return over the horizon is
        the *sum* of these values (its volatility is the square root of that sum).
        """
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        steps = np.arange(1, horizon + 1)
        long_run = self.params.unconditional_variance
        decay = self.params.persistence ** (steps - 1)
        variance = long_run + decay * (self.next_variance - long_run)
        return pd.Series(variance, index=pd.Index(steps, name="horizon"), name="variance")


def garch_variance(
    returns: pd.Series | np.ndarray, params: GarchParams, initial_variance: float | None = None
) -> np.ndarray:
    """Run the variance recursion for given parameters.

    Returns ``len(returns) + 1`` values: the last one is the forecast for the date after
    the sample. The first value is ``initial_variance`` (default: the long-run variance),
    since nothing is known before the first return.
    """
    r = _as_array(returns, minimum=1)
    start = params.unconditional_variance if initial_variance is None else initial_variance
    if not start > 0:
        raise ValueError("initial_variance must be positive")
    theta = np.array([params.mu, params.omega, params.alpha, params.beta])
    return _variance_path(theta, r, start)


def fit_garch(returns: pd.Series | np.ndarray) -> GarchFit:
    """Estimate a GARCH(1,1) by Gaussian maximum likelihood.

    Log-likelihood::

        L = -1/2 * sum_t [ ln(2 pi) + ln(sigma_t^2) + e_t^2 / sigma_t^2 ]

    Estimates remain consistent when the shocks are not normal (quasi maximum likelihood),
    but the usual standard errors do not. We report the robust "sandwich" version of
    Bollerslev & Wooldridge (1992), inv(H) (sum_t s_t s_t') inv(H), with s_t the gradient
    of each term and H the Hessian of L.

    Args:
        returns: periodic returns in decimal units, oldest first, without missing values.
            At least 50, but a reliable fit usually takes several years of daily data.

    Raises:
        ValueError: on too short, missing or constant data.
        RuntimeError: if the optimiser fails from every starting point.
    """
    r = _as_array(returns, minimum=MIN_OBSERVATIONS)
    # Fit on returns rescaled to unit variance, where omega is near 0.01 to 1 rather than
    # 1e-6: much easier for the optimiser. Rescaling a GARCH process gives a GARCH process.
    scale = float(r.std())
    if np.ptp(r) == 0 or scale < 1e-14:
        raise ValueError("constant returns have no volatility to model")
    x = r / scale
    start_variance = 1.0  # the recursion starts at the sample variance

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        value, scores = _log_likelihood(theta, x, start_variance)
        return -value / len(x), -scores.sum(axis=0) / len(x)

    # The likelihood is flat along alpha + beta = constant, and may have a local maximum:
    # try a few typical parameter pairs, all with a long-run variance of 1.
    best = None
    for alpha, beta in [(0.05, 0.90), (0.10, 0.80), (0.20, 0.50), (0.02, 0.97)]:
        result = minimize(
            objective,
            np.array([x.mean(), 1.0 - alpha - beta, alpha, beta]),
            jac=True,
            method="SLSQP",
            bounds=[(x.min(), x.max()), (1e-8, 10.0), (0.0, 1.0), (0.0, 1.0)],
            constraints={
                "type": "ineq",
                "fun": lambda p: MAX_PERSISTENCE - p[2] - p[3],
                "jac": lambda p: np.array([0.0, 0.0, -1.0, -1.0]),
            },
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if np.isfinite(result.fun) and result.success and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        raise RuntimeError("GARCH estimation did not converge")

    theta = best.x
    # The solver may overshoot a constraint by a rounding error.
    theta[2:] = np.maximum(theta[2:], 0.0)
    theta[2:] *= min(1.0, MAX_PERSISTENCE / max(theta[2:].sum(), MAX_PERSISTENCE))
    # Back to the original units: mu scales like returns, omega like a variance.
    units = np.array([scale, scale**2, 1.0, 1.0])
    params = GarchParams(*(float(value) for value in theta * units))
    errors = _robust_errors(theta, x, start_variance) * units

    variance = _variance_path(theta, x, start_variance) * scale**2
    index = returns.index if isinstance(returns, pd.Series) else pd.RangeIndex(len(r))
    sigma = np.sqrt(variance[:-1])
    return GarchFit(
        params=params,
        std_errors=pd.Series(errors, index=PARAMETER_NAMES),
        # Density of r = density of x / scale.
        log_likelihood=float(-best.fun * len(x) - len(x) * np.log(scale)),
        conditional_volatility=pd.Series(sigma, index=index, name="volatility"),
        standardized_residuals=pd.Series((r - params.mu) / sigma, index=index, name="z"),
        next_variance=float(variance[-1]),
    )


def simulate_garch(
    params: GarchParams,
    n: int,
    rng: np.random.Generator | None = None,
    degrees_of_freedom: float | None = None,
    burn_in: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a GARCH(1,1) path.

    Args:
        params: model parameters.
        n: number of returns.
        rng: random generator, for reproducible results.
        degrees_of_freedom: None for normal shocks, or a number above 2 for Student-t
            shocks (rescaled to variance 1), which give fatter tails.
        burn_in: extra periods simulated first and dropped, so that the path does not
            depend on starting at the long-run variance.

    Returns:
        (returns, conditional volatilities), two arrays of length ``n``.
    """
    if n < 1 or burn_in < 0:
        raise ValueError("n must be positive and burn_in non-negative")
    rng = np.random.default_rng() if rng is None else rng
    total = n + burn_in
    if degrees_of_freedom is None:
        z = rng.standard_normal(total)
    elif degrees_of_freedom > 2:
        nu = degrees_of_freedom
        z = rng.standard_t(nu, total) * np.sqrt((nu - 2.0) / nu)
    else:
        raise ValueError("degrees_of_freedom must be above 2 for a finite variance")

    # e_t^2 = sigma_t^2 z_t^2 makes the coefficient random, so no linear filter: plain loop.
    variance = np.empty(total)
    current = params.unconditional_variance
    for t, squared in enumerate((z**2).tolist()):
        variance[t] = current
        current = params.omega + (params.alpha * squared + params.beta) * current
    sigma = np.sqrt(variance)
    return (params.mu + sigma * z)[burn_in:], sigma[burn_in:]


def _as_array(returns: pd.Series | np.ndarray, minimum: int) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or len(r) < minimum:
        raise ValueError(f"returns must be one-dimensional with at least {minimum} values")
    if not np.isfinite(r).all():
        raise ValueError("returns contains missing or infinite values")
    return r


def _decay_filter(inputs: np.ndarray, beta: float, start: float) -> np.ndarray:
    """y_0 = start, then y_t = inputs_{t-1} + beta * y_{t-1}. One value longer than inputs."""
    tail, _ = lfilter([1.0], [1.0, -beta], inputs, zi=[beta * start])
    return np.concatenate([[start], tail])


def _variance_path(theta: np.ndarray, r: np.ndarray, start: float) -> np.ndarray:
    mu, omega, alpha, beta = theta
    return _decay_filter(omega + alpha * (r - mu) ** 2, beta, start)


def _log_likelihood(theta: np.ndarray, r: np.ndarray, start: float) -> tuple[float, np.ndarray]:
    """Log-likelihood and its gradient per observation (T x 4)."""
    mu, _, alpha, beta = theta
    e = r - mu
    full = _variance_path(theta, r, start)
    v = full[:-1]
    value = -0.5 * float(np.sum(np.log(2.0 * np.pi) + np.log(v) + e**2 / v))

    # Differentiating the recursion gives the same recursion with another input:
    # dv_t = d(omega + alpha e^2 + [beta] v)_{t-1} + beta dv_{t-1}, from dv_0 = 0.
    inputs = (-2.0 * alpha * e, np.ones_like(e), e**2, v)
    dv = np.column_stack([_decay_filter(i, beta, 0.0)[:-1] for i in inputs])
    scores = 0.5 * ((e**2 / v - 1.0) / v)[:, None] * dv
    scores[:, 0] += e / v  # mu also appears directly in the residual
    return value, scores


def _robust_errors(theta: np.ndarray, r: np.ndarray, start: float) -> np.ndarray:
    missing = np.full(4, np.nan)
    if min(theta[2], theta[3]) < 1e-6 or theta[2] + theta[3] > MAX_PERSISTENCE - 1e-6:
        return missing
    # Central differences of the exact gradient.
    steps = 1e-5 * np.maximum(np.abs(theta), 1e-2)
    hessian = np.empty((4, 4))
    for i, h in enumerate(steps):
        shift = np.zeros(4)
        shift[i] = h
        up = _log_likelihood(theta + shift, r, start)[1].sum(axis=0)
        down = _log_likelihood(theta - shift, r, start)[1].sum(axis=0)
        hessian[i] = (up - down) / (2.0 * h)
    hessian = (hessian + hessian.T) / 2.0
    # At a proper maximum the Hessian is negative definite.
    if not np.isfinite(hessian).all() or np.linalg.eigvalsh(hessian)[-1] >= 0:
        return missing
    scores = _log_likelihood(theta, r, start)[1]
    inverse = np.linalg.inv(hessian)
    return np.sqrt(np.diag(inverse @ (scores.T @ scores) @ inverse))
