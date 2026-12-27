"""Is a Sharpe ratio skill, or luck after many tries?

A measured Sharpe ratio is an estimate, so it has an error bar. This module
answers three questions, each one harder than the previous:

1. How precise is it?  ``sharpe_standard_error`` (Lo 2002, Mertens 2002).
2. Is the true Sharpe above a benchmark?  ``probabilistic_sharpe_ratio`` and
   ``minimum_track_record_length`` (Bailey & Lopez de Prado 2012).
3. Is it still above what the *best of N lucky strategies* would show?
   ``deflated_sharpe_ratio`` (Bailey & Lopez de Prado 2014).

Units, the classic source of errors here:

- Every Sharpe ratio is PER PERIOD (daily for daily returns), never annualized,
  because the formulas count observations. The names say ``_per_period``.
  Convert with ``per_period_sharpe(annual)``: 2.0 a year is 0.126 a day.
- Kurtosis is RAW: 3 for a normal distribution, not 0. The names say ``_raw``.
- Variances of Sharpe ratios are per period too (annual variance / 252).

All formulas assume returns that are independent over time. Positive
autocorrelation makes the true error bar wider than what is reported here; use
``bootstrap.bootstrap_ci`` in that case.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from mini_quant.metrics import TRADING_DAYS
from mini_quant.validation._inputs import ReturnMatrix, ReturnSeries, clean_matrix, clean_series


def per_period_sharpe(sharpe_annual: float, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualized -> per-period Sharpe ratio: divide by sqrt(periods_per_year)."""
    return sharpe_annual / np.sqrt(periods_per_year)


@dataclass(frozen=True)
class SharpeMoments:
    """The four numbers the formulas need. Build it by hand to use published figures."""

    n_obs: int
    sharpe_per_period: float
    skew: float = 0.0
    kurtosis_raw: float = 3.0  # 3 = normal distribution

    def __post_init__(self) -> None:
        if self.n_obs < 2:
            raise ValueError("n_obs must be at least 2")
        # True for every distribution, so a violation almost always means that
        # excess kurtosis was passed instead of raw kurtosis.
        if self.kurtosis_raw < 1.0 + self.skew**2 - 1e-9:
            raise ValueError("kurtosis_raw must be >= 1 + skew**2 (did you pass excess kurtosis?)")

    @property
    def variance_factor(self) -> float:
        """n * Var(estimated Sharpe) = 1 - skew * SR + (kurtosis_raw - 1) / 4 * SR**2."""
        sr = self.sharpe_per_period
        return 1.0 - self.skew * sr + (self.kurtosis_raw - 1.0) / 4.0 * sr**2


SharpeInput = ReturnSeries | SharpeMoments


def sharpe_moments(returns: SharpeInput) -> SharpeMoments:
    """Measure the per-period Sharpe ratio, skew and raw kurtosis of returns.

    Pass returns in excess of the risk-free rate if that rate matters. NaN are dropped.
    """
    if isinstance(returns, SharpeMoments):
        return returns
    x = clean_series(returns)
    std = x.std(ddof=1)  # same convention as metrics.sharpe_ratio
    if std < 1e-12:
        raise ValueError("returns have zero volatility: the Sharpe ratio is undefined")
    return SharpeMoments(
        n_obs=len(x),
        sharpe_per_period=float(x.mean() / std),
        skew=float(stats.skew(x)),
        kurtosis_raw=float(stats.kurtosis(x, fisher=False)),  # fisher=False -> raw
    )


def sharpe_standard_error(returns: SharpeInput) -> float:
    """Standard error of the per-period Sharpe ratio.

    Formula (Mertens 2002)::

        SE = sqrt((1 - skew * SR + (kurtosis_raw - 1) / 4 * SR**2) / (n - 1))

    With normal returns (skew 0, kurtosis 3) it is the formula of Lo (2002),
    sqrt((1 + SR**2 / 2) / n). Dividing by n - 1 follows Bailey & Lopez de Prado.
    Crash risk (negative skew, fat tails) widens the error bar.

    Multiply by sqrt(periods_per_year) for the error of the annualized Sharpe.
    """
    m = sharpe_moments(returns)
    return float(np.sqrt(m.variance_factor / (m.n_obs - 1)))


def probabilistic_sharpe_ratio(
    returns: SharpeInput, benchmark_sharpe_per_period: float = 0.0
) -> float:
    """Confidence that the true Sharpe ratio is above a benchmark (PSR).

    Formula (Bailey & Lopez de Prado 2012)::

        PSR = Phi((SR - SR_benchmark) / SE(SR))

    Phi is the normal CDF. 1 - PSR is a one-sided p-value for a strategy that was
    tested ALONE. After a search over many strategies use the deflated version.
    """
    m = sharpe_moments(returns)
    z = (m.sharpe_per_period - benchmark_sharpe_per_period) / sharpe_standard_error(m)
    return float(stats.norm.cdf(z))


def minimum_track_record_length(
    returns: SharpeInput,
    benchmark_sharpe_per_period: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """Number of observations needed for the PSR to reach ``confidence``.

    Formula (Bailey & Lopez de Prado 2012)::

        MinTRL = 1 + variance_factor * (Phi^-1(confidence) / (SR - SR_benchmark))**2

    Example: an annual Sharpe of 2 on daily normal returns needs 2.73 years to be
    declared above 1 with 95% confidence.

    Returns:
        A count of periods (days for daily returns), or infinity when the measured
        Sharpe is not above the benchmark: more of the same data never proves it.
    """
    if not 0.5 <= confidence < 1.0:
        raise ValueError("confidence must be in [0.5, 1)")
    m = sharpe_moments(returns)
    gap = m.sharpe_per_period - benchmark_sharpe_per_period
    if gap <= 0:
        return float("inf")
    return float(1.0 + m.variance_factor * (stats.norm.ppf(confidence) / gap) ** 2)


def smallest_detectable_sharpe(
    n_obs: int, n_trials: int = 1, level: float = 0.05, power: float = 0.5
) -> float:
    """True Sharpe (per period) that a study finds with probability ``power``.

    "Nothing survived the correction" only means something if a good strategy could have
    survived. After Bonferroni, or the first step of Holm, the best of N strategies needs
    a one-sided p-value below level / N::

        SR = (Phi^-1(1 - level / N) + Phi^-1(power)) / sqrt(n)

    With ``power=0.5`` this is also the *measured* Sharpe needed to pass. The error bar is
    the one of a small Sharpe ratio on independent returns, 1 / sqrt(n).
    """
    if n_obs < 2 or n_trials < 1:
        raise ValueError("n_obs must be at least 2 and n_trials at least 1")
    if not (0.0 < level < 1.0 and 0.0 < power < 1.0):
        raise ValueError("level and power must be in (0, 1)")
    return float((stats.norm.isf(level / n_trials) + stats.norm.ppf(power)) / np.sqrt(n_obs))


def expected_max_sharpe(n_trials: float, var_of_trial_sharpes_per_period: float) -> float:
    """Sharpe ratio (per period) that the best of N skill-less strategies shows on average.

    Formula (Bailey & Lopez de Prado 2014, from extreme value theory)::

        SR_0 = sqrt(V) * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N * e)))

    with V the variance of the Sharpe ratios across trials and g = 0.5772 (Euler's
    constant). Example: among 100 worthless strategies, the best one is about 2.5
    standard deviations above zero.

    The approximation is within 3% of the exact value from N = 3 (8% too low at N = 2).

    Args:
        n_trials: number of INDEPENDENT trials; may be fractional, since
            ``effective_number_of_trials`` returns an estimate.
        var_of_trial_sharpes_per_period: variance of per-period Sharpe ratios.
    """
    if not np.isfinite(n_trials) or n_trials < 1:
        raise ValueError("n_trials must be a finite number >= 1")
    v = var_of_trial_sharpes_per_period
    if not np.isfinite(v) or v < 0:
        raise ValueError("the variance of trial Sharpe ratios must be finite and >= 0")
    if n_trials == 1:
        return 0.0  # nothing was selected, so there is no selection bias
    g = np.euler_gamma
    z = (1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * np.e))
    # The formula is asymptotic in N and turns negative just above N = 1, while the
    # true expected maximum of N >= 1 centered variables never is.
    return float(np.sqrt(v) * max(z, 0.0))


def deflated_sharpe_ratio(
    returns: SharpeInput, n_trials: float, var_of_trial_sharpes_per_period: float
) -> float:
    """Confidence that the best strategy of a search has a true Sharpe above zero (DSR).

    Formula (Bailey & Lopez de Prado 2014)::

        DSR = PSR(benchmark = expected_max_sharpe(N, V))

    The bar is raised from 0 to what luck alone gives the winner of N trials.

    How to read it: above 0.95 is good evidence of skill. 1 - DSR is NOT an exact
    p-value. The best of N noise strategies scores around 0.5 but lands above 0.95
    far less than 5% of the time, because a maximum varies less than a single
    Sharpe. The test is therefore conservative.

    Args:
        returns: returns of the SELECTED strategy.
        n_trials: every independent variant that was tried, also the abandoned ones.
        var_of_trial_sharpes_per_period: variance of the Sharpe ratios of all trials.
    """
    bar = expected_max_sharpe(n_trials, var_of_trial_sharpes_per_period)
    return probabilistic_sharpe_ratio(returns, bar)


def effective_number_of_trials(trial_returns: ReturnMatrix) -> float:
    """Estimate how many independent trials a set of correlated trials is worth.

    Testing a 50-day then a 51-day average is not two independent attempts.

    Method: take the eigenvalues of the correlation matrix of trial returns and
    count each one, up to a maximum of 1::

        N_eff = sum_i min(eigenvalue_i, 1)

    An eigenvalue above 1 is a direction shared by several trials, so it counts
    once. It gives the right answer in the cases we know:

    - N uncorrelated trials: N eigenvalues equal to 1, N_eff = N;
    - K groups of identical trials: N_eff = K;
    - N trials with the same pairwise correlation rho: N_eff = rho + (1 - rho) * N,
      the interpolation proposed by Bailey & Lopez de Prado (2014).

    It is a smooth relative of the eigenvalue count of Li & Ji (2005) in genetics.

    Limits:

    - A heuristic, not a theorem: no single number describes every correlation matrix.
    - Noise spreads the eigenvalues around 1, so independent trials are slightly
      under-counted (about 13% when there are 10 dates per trial). The effect on the
      DSR is small since the bar grows like sqrt(log N).
    - Only linear correlation is seen, and only the trials you recorded.
    - A shared factor also shrinks the spread V of the trial Sharpes. Using both V
      and N_eff then lowers the bar a little too much. For the strictest verdict,
      pass the raw number of trials instead.
    """
    x, _ = clean_matrix(trial_returns)
    if x.shape[1] == 1:
        return 1.0
    eigenvalues = np.linalg.eigvalsh(np.corrcoef(x, rowvar=False))
    return float(np.clip(np.clip(eigenvalues, 0.0, 1.0).sum(), 1.0, x.shape[1]))


@dataclass(frozen=True)
class DeflatedSharpeResult:
    best_trial: object  # column name of the trial with the highest Sharpe
    sharpe_per_period: float  # its Sharpe ratio
    n_trials: float  # independent trials used for the deflation
    var_of_trial_sharpes_per_period: float
    expected_max_sharpe_per_period: float  # the bar set by luck
    psr: float  # naive confidence, as if the winner had been the only trial
    dsr: float  # confidence after accounting for the search


def deflate_best_trial(
    trial_returns: ReturnMatrix, n_trials: float | None = None
) -> DeflatedSharpeResult:
    """Pick the best trial of a (dates x trials) table and deflate its Sharpe ratio.

    Args:
        trial_returns: returns of ALL the trials, not only the promising ones.
        n_trials: independent trials; default ``effective_number_of_trials``.
    """
    x, names = clean_matrix(trial_returns)
    sharpes = x.mean(axis=0) / x.std(axis=0, ddof=1)
    best = int(sharpes.argmax())
    n = effective_number_of_trials(x) if n_trials is None else float(n_trials)
    variance = float(sharpes.var(ddof=1)) if len(sharpes) > 1 else 0.0
    if len(sharpes) == 1 and n > 1:
        raise ValueError("one column cannot give the variance of n_trials > 1 Sharpe ratios")
    moments = sharpe_moments(x[:, best])
    return DeflatedSharpeResult(
        best_trial=names[best],
        sharpe_per_period=moments.sharpe_per_period,
        n_trials=n,
        var_of_trial_sharpes_per_period=variance,
        expected_max_sharpe_per_period=expected_max_sharpe(n, variance),
        psr=probabilistic_sharpe_ratio(moments),
        dsr=deflated_sharpe_ratio(moments, n, variance),
    )
