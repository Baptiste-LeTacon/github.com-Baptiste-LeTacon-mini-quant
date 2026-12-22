"""Value at Risk, Expected Shortfall, and tests of VaR forecasts.

Sign convention: **losses are positive**. A VaR of 0.02 means "a 2% loss". The estimate
can be negative when even the bad days are profitable.

With L = -return and a confidence level such as 0.95::

    VaR = smallest x with P(L <= x) >= level          (exceeded on about 5% of days)
    ES  = 1 / (1 - level) * integral of VaR_u for u from level to 1

ES is the average loss in the tail, "how bad is it when it is bad?", so ES >= VaR.
Everything is for the period of the input: daily returns give a one-day VaR.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlog1py, xlogy

from mini_quant.risk.garch import fit_garch

Returns = pd.Series | np.ndarray


@dataclass(frozen=True)
class TailRisk:
    """VaR and expected shortfall, as positive numbers for losses."""

    var: float
    es: float
    level: float


def historical_var(returns: Returns, level: float = 0.95) -> TailRisk:
    """VaR and ES of the empirical distribution. No model: the past days are the scenarios.

    ES averages exactly the worst (1 - level) * T days, giving the last one a partial
    weight when that number is not whole (Acerbi & Tasche, 2002).
    """
    losses = np.sort(-_clean(returns, level))[::-1]  # worst first
    # Rounding protects from 0.05 * 100 = 5.000000000000004 taking a sixth day.
    tail = round((1.0 - level) * len(losses), 9)
    whole = int(np.floor(tail))
    # level * T losses must be <= VaR, so the VaR is the first loss not entirely in the tail.
    var = float(losses[min(whole, len(losses) - 1)])
    total = losses[:whole].sum() + (tail - whole) * var
    # If fewer than one day is in the tail, both are the worst day.
    return TailRisk(var=var, es=float(total / tail), level=level)


def gaussian_var(returns: Returns, level: float = 0.95) -> TailRisk:
    """VaR and ES of a normal distribution with the sample mean and volatility.

    Formula, with z = quantile(level) and phi the normal density::

        VaR = -mean + std * z
        ES  = -mean + std * phi(z) / (1 - level)

    Simple, but financial tails are fatter than normal: too optimistic at high levels.
    """
    mean, std = _moments(_clean(returns, level))
    z = stats.norm.ppf(level)
    return TailRisk(
        var=float(-mean + std * z),
        es=float(-mean + std * stats.norm.pdf(z) / (1.0 - level)),
        level=level,
    )


def cornish_fisher_var(returns: Returns, level: float = 0.95) -> TailRisk:
    """Gaussian VaR corrected for skewness S and excess kurtosis K ("modified VaR").

    Cornish & Fisher (1937) expansion of the lower quantile z = quantile(1 - level)::

        z_cf = z + (z^2 - 1) S / 6 + (z^3 - 3z) K / 24 - (2z^3 - 5z) S^2 / 36
        VaR  = -(mean + std * z_cf)

    ES integrates the same expansion over the tail. It is a polynomial in z, so the
    integral has a closed form based on the moments of a truncated normal.

    The expansion is only meant for moderate S and K. A warning is given when the
    adjusted quantile stops increasing in the tail, where it is no longer a quantile (see
    Maillard, 2012, "A User's Guide to the Cornish Fisher Expansion").
    """
    r = _clean(returns, level)
    mean, std = _moments(r)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r))  # excess: 0 for a normal
    # Coefficients of 1, z, z^2, z^3.
    coefficients = np.array(
        [
            -skew / 6.0,
            1.0 - kurt / 8.0 + 5.0 * skew**2 / 36.0,
            skew / 6.0,
            kurt / 24.0 - skew**2 / 18.0,
        ]
    )
    tail = 1.0 - level
    z = stats.norm.ppf(tail)

    # Slope of the expansion over 99% of the tail. The rest has almost no effect on ES, and
    # the slope always turns negative somewhere far out when the kurtosis is below 3.
    grid = np.linspace(stats.norm.ppf(tail / 100.0), z, 200)
    if (np.polynomial.Polynomial(coefficients).deriv()(grid) <= 0).any():
        warnings.warn(
            f"Cornish-Fisher is unreliable here (skew {skew:.2f}, excess kurtosis {kurt:.2f})",
            stacklevel=2,
        )

    # E[Z^k | Z <= z] for a standard normal, k = 0..3, by integration by parts.
    hazard = stats.norm.pdf(z) / tail
    tail_moments = np.array([1.0, -hazard, 1.0 - z * hazard, -(z**2 + 2.0) * hazard])
    return TailRisk(
        var=float(-(mean + std * coefficients @ z ** np.arange(4))),
        es=float(-(mean + std * coefficients @ tail_moments)),
        level=level,
    )


def student_t_var(returns: Returns, level: float = 0.95) -> TailRisk:
    """VaR and ES of a Student-t distribution fitted by maximum likelihood.

    Formula, with q = t-quantile(level), f the t density and nu the degrees of freedom::

        VaR = -loc + scale * q
        ES  = -loc + scale * f(q) / (1 - level) * (nu + q^2) / (nu - 1)

    ``scale`` is not the volatility, which is scale * sqrt(nu / (nu - 2)).
    See McNeil, Frey & Embrechts, "Quantitative Risk Management", for the ES formula.
    """
    r = _clean(returns, level)
    mean, std = _moments(r)
    # Fit standardised data: scipy's optimiser uses absolute tolerances.
    nu, loc, scale = stats.t.fit((r - mean) / std)
    if nu <= 1.0:
        raise ValueError("the fitted tails are so fat that expected shortfall is infinite")
    loc, scale = mean + std * loc, std * scale
    q = stats.t.ppf(level, nu)
    ratio = stats.t.pdf(q, nu) / (1.0 - level) * (nu + q**2) / (nu - 1.0)
    return TailRisk(var=float(-loc + scale * q), es=float(-loc + scale * ratio), level=level)


def filtered_historical_var(returns: Returns, level: float = 0.95) -> TailRisk:
    """Historical simulation on GARCH-standardised returns, for the *next* period.

    Barone-Adesi, Giannopoulos & Vosper (1999). Plain historical VaR reacts slowly: it
    treats a calm past day and today's storm alike. So we::

        1. fit a GARCH(1,1) and take the shocks z_t = (r_t - mu) / sigma_t
        2. rescale them to tomorrow's volatility: scenarios = mu + sigma_{T+1} * z_t
        3. read the historical VaR and ES of these scenarios

    The shape of the tail comes from the data, its size from current volatility.
    """
    r = _clean(returns, level)
    fit = fit_garch(r)
    shocks = fit.standardized_residuals.to_numpy()
    return historical_var(fit.params.mu + np.sqrt(fit.next_variance) * shocks, level)


def rolling_var(
    returns: pd.Series,
    window: int = 250,
    level: float = 0.95,
    estimator: Callable[[Returns, float], TailRisk] = historical_var,
) -> pd.DataFrame:
    """Out-of-sample VaR and ES forecasts, ready for the backtests below.

    The row at date t uses the ``window`` returns *before* t, never the return of t, so it
    can be compared directly with it.

    Returns:
        Columns ``var`` and ``es``, for every date after the first ``window``.
    """
    r = pd.Series(returns, dtype=float)
    if r.isna().any():
        raise ValueError("returns contains missing values")
    if not 2 <= window < len(r):
        raise ValueError("window must be at least 2 and shorter than the sample")
    values = r.to_numpy()
    rows = [estimator(values[t - window : t], level) for t in range(window, len(r))]
    return pd.DataFrame(
        {"var": [row.var for row in rows], "es": [row.es for row in rows]}, index=r.index[window:]
    )


# --------------------------------------------------------------------------------------
# Backtests
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LikelihoodRatio:
    """A likelihood ratio test. A small p-value rejects the VaR model."""

    statistic: float
    p_value: float


@dataclass(frozen=True)
class ChristoffersenResult:
    """Coverage, independence, and both together (Christoffersen, 1998)."""

    unconditional_coverage: LikelihoodRatio
    independence: LikelihoodRatio
    conditional_coverage: LikelihoodRatio


def var_exceedances(returns: pd.Series, var: pd.Series | float) -> pd.Series:
    """True on days when the loss was larger than the VaR forecast.

    A VaR Series is aligned on its own dates, so the first days without forecast drop out.
    """
    r = pd.Series(returns, dtype=float)
    forecast = var.astype(float) if isinstance(var, pd.Series) else pd.Series(var, index=r.index)
    if not forecast.index.isin(r.index).all():
        raise ValueError("every VaR forecast needs a return on the same date")
    r = r.reindex(forecast.index)
    # NaN comparisons are False: a missing day would silently count as a success.
    if r.isna().any() or forecast.isna().any():
        raise ValueError("returns and VaR must not contain missing values")
    return -r > forecast


def kupiec_test(exceedances: pd.Series | np.ndarray, level: float = 0.95) -> LikelihoodRatio:
    """Kupiec (1995) proportion-of-failures test: is the *number* of exceedances right?

    Formula, with n days, x exceedances and p = 1 - level::

        LR = 2 * [ ln L(x / n) - ln L(p) ],   ln L(q) = x ln(q) + (n - x) ln(1 - q)

    LR follows a chi-squared with 1 degree of freedom in large samples. The test is weak on
    short ones: over 255 days at 99%, up to 6 exceedances (2.55 expected) are not rejected.
    """
    hits = _check_hits(exceedances, level)
    p, n, x = 1.0 - level, len(hits), int(hits.sum())
    statistic = 2.0 * (_bernoulli(x, n - x, x / n) - _bernoulli(x, n - x, p))
    return _chi_squared(statistic, 1)


def christoffersen_test(
    exceedances: pd.Series | np.ndarray, level: float = 0.95
) -> ChristoffersenResult:
    """Christoffersen (1998) test: right number of exceedances, and *not clustered*?

    A VaR that ignores volatility may have the right count, but with all exceedances in the
    same crisis. The independence test compares a first-order Markov chain, where
    p01 = P(hit | no hit yesterday) and p11 = P(hit | hit yesterday) may differ, with a
    single probability. Then::

        LR_conditional = LR_unconditional + LR_independence     chi-squared, 2 df

    The independence part uses the n - 1 pairs of consecutive days and the coverage part all
    n days, the usual convention; the difference vanishes in large samples.
    """
    hits = _check_hits(exceedances, level)
    if len(hits) < 2:
        raise ValueError("the independence test needs at least two days")
    before, after = hits[:-1], hits[1:]
    n01, n00 = int((~before & after).sum()), int((~before & ~after).sum())
    n11, n10 = int((before & after).sum()), int((before & ~after).sum())

    # max(..., 1): an empty state has no observations, hence no likelihood either.
    p01, p11 = n01 / max(n00 + n01, 1), n11 / max(n10 + n11, 1)
    pooled = (n01 + n11) / (len(hits) - 1)
    markov = _bernoulli(n01, n00, p01) + _bernoulli(n11, n10, p11)
    independence = _chi_squared(2.0 * (markov - _bernoulli(n01 + n11, n00 + n10, pooled)), 1)
    coverage = kupiec_test(hits, level)
    return ChristoffersenResult(
        unconditional_coverage=coverage,
        independence=independence,
        conditional_coverage=_chi_squared(coverage.statistic + independence.statistic, 2),
    )


# --------------------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------------------


def _check_level(level: float) -> None:
    if not 0.5 <= level < 1.0:
        raise ValueError("level is a confidence level in [0.5, 1), e.g. 0.95 rather than 0.05")


def _clean(returns: Returns, level: float) -> np.ndarray:
    """Drop missing values (e.g. the first day of pct_change()) and validate."""
    _check_level(level)
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    r = r[~np.isnan(r)]
    if len(r) < 2 or np.isinf(r).any():
        raise ValueError("VaR needs at least two finite returns")
    return r


def _moments(r: np.ndarray) -> tuple[float, float]:
    mean, std = float(r.mean()), float(r.std(ddof=1))
    if std <= 1e-14:
        raise ValueError("a parametric VaR needs returns that vary")
    return mean, std


def _check_hits(exceedances: pd.Series | np.ndarray, level: float) -> np.ndarray:
    _check_level(level)
    hits = np.asarray(exceedances)
    if hits.ndim != 1 or len(hits) == 0 or not np.isin(hits, [0, 1]).all():
        raise ValueError("exceedances must be a non-empty sequence of booleans")
    return hits.astype(bool)


def _bernoulli(successes: int, failures: int, p: float) -> float:
    """Log-likelihood, with the convention 0 * ln(0) = 0."""
    return float(xlogy(successes, p) + xlog1py(failures, -p))


def _chi_squared(statistic: float, df: int) -> LikelihoodRatio:
    statistic = max(statistic, 0.0)  # rounding can give -1e-15
    return LikelihoodRatio(statistic=statistic, p_value=float(stats.chi2.sf(statistic, df)))
