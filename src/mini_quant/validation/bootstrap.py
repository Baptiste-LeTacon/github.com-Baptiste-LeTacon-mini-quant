"""Bootstrap for time series, and tests for "the best of many strategies".

The ordinary bootstrap redraws single days, which destroys autocorrelation and
volatility clustering. The stationary bootstrap (Politis & Romano 1994) redraws
blocks of consecutive days whose random length has a geometric distribution, so
the short-term memory of returns survives in the resampled histories.

On top of it, two tests of the null hypothesis "no strategy beats the benchmark",
which account for the fact that we look at the best of many strategies:

- the Reality Check (White 2000);
- the test for Superior Predictive Ability, SPA (Hansen 2005), which has more
  power when the set contains poor strategies.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini_quant.validation._inputs import (
    ReturnMatrix,
    ReturnSeries,
    as_generator,
    clean_matrix,
    clean_series,
)


def stationary_bootstrap_indices(
    n_obs: int,
    block_length: float,
    n_boot: int,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Row positions of resampled histories, shape (n_boot, n_obs).

    Each day, with probability 1 / block_length, jump to a random date; otherwise
    move to the next date (after the last date comes the first one).

    Args:
        n_obs: length of the history.
        block_length: AVERAGE block length, >= 1. 1 is the ordinary bootstrap.
        n_boot: number of resampled histories.
        rng: generator or seed.
    """
    if n_obs < 1 or n_boot < 1:
        raise ValueError("n_obs and n_boot must be at least 1")
    if not np.isfinite(block_length) or block_length < 1:
        raise ValueError("block_length must be a finite number >= 1")
    gen = as_generator(rng)
    jump = gen.random((n_boot, n_obs)) < 1.0 / block_length
    jump[:, 0] = True
    target = gen.integers(0, n_obs, size=(n_boot, n_obs))
    # For each day, the position of the latest jump: this replaces a loop over days.
    day = np.arange(n_obs)
    last_jump = np.maximum.accumulate(np.where(jump, day, 0), axis=1)
    return (np.take_along_axis(target, last_jump, axis=1) + day - last_jump) % n_obs


def _autocovariance(x: np.ndarray) -> np.ndarray:
    """Autocovariances at lags 0..n-1 of each column (divisor n), through the FFT."""
    n = len(x)
    centered = x - x.mean(axis=0)
    # Zero padding to 2n avoids wrapping the end of the series onto its start.
    spectrum = np.fft.rfft(centered, n=2 * n, axis=0)
    return np.fft.irfft(np.abs(spectrum) ** 2, n=2 * n, axis=0)[:n] / n


def optimal_block_length(returns: ReturnSeries) -> float:
    """Average block length for the stationary bootstrap, chosen from the data.

    Method of Politis & White (2004), with the correction of Patton, Politis &
    White (2009)::

        b = (G / g)**(2/3) * n**(1/3)
        g = sum_k w(k/M) * R(k)          long-run variance
        G = sum_k w(k/M) * |k| * R(k)    how slowly the memory decays

    R(k) is the autocovariance at lag k, w a flat-top window equal to 1 up to M/2
    then falling linearly to 0 at M. M is twice the lag after which correlations
    are no longer distinguishable from zero.

    The rule minimizes the error on the variance of the MEAN. It is a sensible
    default, not an optimum, for other statistics. In particular it only sees
    linear autocorrelation, not volatility clustering.

    Returns:
        A length between 1 and min(3 * sqrt(n), n / 3).
    """
    x = clean_series(returns, min_obs=10)
    n = len(x)
    if np.ptp(x) <= 1e-12:
        raise ValueError("returns are constant")
    acov = _autocovariance(x[:, None])[:, 0]

    # Rules of thumb recommended in the papers.
    run = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    max_lag = min(int(np.ceil(np.sqrt(n))) + run, n - 1)
    significant = np.abs(acov[1 : max_lag + 1] / acov[0]) >= 2.0 * np.sqrt(np.log10(n) / n)

    # Smallest m such that lags m+1 .. m+run are all insignificant.
    windows = np.lib.stride_tricks.sliding_window_view(significant, min(run, max_lag))
    quiet = np.flatnonzero(~windows.any(axis=1))
    if len(quiet):
        m = int(quiet[0])
    else:  # memory everywhere: keep the last significant lag
        m = int(np.flatnonzero(significant)[-1]) + 1
    big_m = min(2 * m, max_lag)

    k = np.arange(1, big_m + 1)
    weight = np.minimum(1.0, 2.0 * (1.0 - k / big_m)) if big_m else np.empty(0)
    g = acov[0] + 2.0 * np.sum(weight * acov[k])
    big_g = 2.0 * np.sum(weight * k * acov[k])

    upper = min(3.0 * np.sqrt(n), n / 3.0)
    # The flat-top estimate of a variance can come out <= 0 on strongly mean-reverting
    # data. The formula then has no meaning, and the longest block is the safe choice.
    if g <= 0:
        return float(upper)
    return float(np.clip((abs(big_g) / g) ** (2.0 / 3.0) * n ** (1.0 / 3.0), 1.0, upper))


@dataclass(frozen=True)
class BootstrapCI:
    estimate: float  # statistic on the original data
    lower: float
    upper: float
    confidence: float
    standard_error: float
    block_length: float
    samples: np.ndarray  # the statistic on each resampled history


def bootstrap_ci(
    data: ReturnSeries | pd.DataFrame,
    statistic: Callable[[np.ndarray], float],
    confidence: float = 0.95,
    n_boot: int = 2000,
    block_length: float | None = None,
    method: str = "percentile",
    rng: np.random.Generator | int | None = None,
) -> BootstrapCI:
    """Confidence interval of any statistic of a time series.

    Example: ``bootstrap_ci(returns, metrics.sharpe_ratio, rng=0)``.

    Args:
        data: returns. A 2-D table is resampled by whole rows, which keeps the link
            between columns, e.g. for the difference between two Sharpe ratios.
        statistic: receives an array shaped like ``data`` and returns a number.
        confidence: 0.95 for a 95% interval.
        n_boot: number of resampled histories.
        block_length: average block; default ``optimal_block_length`` (the largest
            over the columns for a table).
        method: "percentile" takes the quantiles of the resampled statistics;
            "basic" mirrors them around the estimate (2 * estimate - quantile).
        rng: generator or seed.

    On short or strongly autocorrelated samples the true coverage is somewhat below
    the nominal one, as for every block bootstrap: about 86% instead of 90%
    for the mean of 500 days with autocorrelation 0.5. Statistics that depend on the
    order of days over long spans, such as the max drawdown, are only approximated.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if method not in ("percentile", "basic"):
        raise ValueError("method must be 'percentile' or 'basic'")
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = clean_series(x)
    else:
        x, _ = clean_matrix(x)
    if block_length is None:
        block_length = max(optimal_block_length(column) for column in np.atleast_2d(x.T))

    estimate = float(statistic(x))
    indices = stationary_bootstrap_indices(len(x), block_length, n_boot, rng)
    samples = np.array([float(statistic(x[row])) for row in indices])
    if not np.isfinite(samples).all():
        raise ValueError("the statistic is not finite on some resampled histories")

    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [tail, 1.0 - tail])
    if method == "basic":
        low, high = 2 * estimate - high, 2 * estimate - low
    return BootstrapCI(
        estimate=estimate,
        lower=float(low),
        upper=float(high),
        confidence=confidence,
        standard_error=float(samples.std(ddof=1)) if n_boot > 1 else float("nan"),
        block_length=float(block_length),
        samples=samples,
    )


@dataclass(frozen=True)
class RealityCheckResult:
    statistic: float  # max over strategies of sqrt(n) * mean excess return
    p_value: float
    best_strategy: object
    block_length: float


@dataclass(frozen=True)
class SPAResult:
    statistic: float  # max over strategies of the t-statistic, floored at 0
    p_value: float  # Hansen's "consistent" p-value, the one to report
    p_value_lower: float  # liberal bound
    p_value_upper: float  # conservative bound: all strategies assumed as good as the benchmark
    best_strategy: object  # highest t-statistic
    block_length: float


def _excess_over_benchmark(
    strategy_returns: ReturnMatrix, benchmark: ReturnSeries | float
) -> tuple[np.ndarray, pd.Index]:
    """Strategy minus benchmark returns, after checking that the dates match."""
    frame = pd.DataFrame(strategy_returns).astype(float)
    if np.isscalar(benchmark):
        return clean_matrix(frame - benchmark)
    if isinstance(benchmark, pd.Series) and not frame.index.equals(benchmark.index):
        raise ValueError("the benchmark must have the same dates as the strategies")
    b = np.asarray(benchmark, dtype=float)
    if b.shape != (len(frame),):
        raise ValueError("the benchmark must have one return per date")
    return clean_matrix(frame.sub(b, axis=0))


def _bootstrap_means(
    x: np.ndarray, block_length: float, n_boot: int, rng: np.random.Generator | int | None
) -> np.ndarray:
    """Column means of each resampled history, shape (n_boot, n_strategies)."""
    n = len(x)
    indices = stationary_bootstrap_indices(n, block_length, n_boot, rng)
    # A mean only depends on how many times each date is drawn. Counting the dates
    # then doing one matrix product avoids building n_boot copies of the data.
    offsets = np.arange(n_boot)[:, None] * n
    counts = np.bincount((indices + offsets).ravel(), minlength=n_boot * n)
    return counts.reshape(n_boot, n) @ x / n


def _long_run_variance(x: np.ndarray, block_length: float) -> np.ndarray:
    """Variance of sqrt(n) * mean under the stationary bootstrap (Politis & Romano 1994).

    Exact formula, so it needs no simulation::

        gamma_0 + 2 * sum_i kernel(i) * gamma_i
        kernel(i) = (n-i)/n * (1-q)**i + i/n * (1-q)**(n-i),   q = 1 / block_length
    """
    n = len(x)
    gamma = _autocovariance(x)
    i = np.arange(1, n)
    stay = 1.0 - 1.0 / block_length
    kernel = (n - i) / n * stay**i + i / n * stay ** (n - i)
    return gamma[0] + 2.0 * kernel @ gamma[1:]


def _common_block_length(x: np.ndarray, block_length: float | None) -> float:
    """All strategies must be resampled on the same dates, so they share one length."""
    if block_length is not None:
        return float(block_length)
    return float(np.mean([optimal_block_length(column) for column in x.T]))


def _p_value(simulated: np.ndarray, observed: float) -> float:
    # The + 1 counts the observed value as one of the draws: a p-value of exactly 0
    # cannot be claimed from a finite simulation.
    return float((1 + np.sum(simulated >= observed)) / (1 + len(simulated)))


def reality_check(
    strategy_returns: ReturnMatrix,
    benchmark: ReturnSeries | float = 0.0,
    n_boot: int = 2000,
    block_length: float | None = None,
    rng: np.random.Generator | int | None = None,
) -> RealityCheckResult:
    """White's Reality Check (2000): does the best strategy beat the benchmark?

    Null hypothesis: no strategy has a higher MEAN return than the benchmark.

    Formula::

        V   = max_k sqrt(n) * mean(d_k)               d_k = strategy k - benchmark
        V*  = max_k sqrt(n) * (mean(d*_k) - mean(d_k))     on resampled data
        p   = share of V* that are >= V

    It is not studentized, so the most volatile strategy dominates, and adding bad
    strategies weakens it. ``spa_test`` fixes both.
    """
    x, names = _excess_over_benchmark(strategy_returns, benchmark)
    block = _common_block_length(x, block_length)
    mean = x.mean(axis=0)
    root_n = np.sqrt(len(x))
    statistic = float(root_n * mean.max())
    simulated = root_n * (_bootstrap_means(x, block, n_boot, rng) - mean).max(axis=1)
    return RealityCheckResult(
        statistic=statistic,
        p_value=_p_value(simulated, statistic),
        best_strategy=names[int(mean.argmax())],
        block_length=block,
    )


def spa_test(
    strategy_returns: ReturnMatrix,
    benchmark: ReturnSeries | float = 0.0,
    n_boot: int = 2000,
    block_length: float | None = None,
    rng: np.random.Generator | int | None = None,
) -> SPAResult:
    """Hansen's test for Superior Predictive Ability (2005).

    Null hypothesis: no strategy has a higher MEAN return than the benchmark.

    Formula::

        T    = max(0, max_k sqrt(n) * mean(d_k) / s_k)
        T*   = max(0, max_k sqrt(n) * (mean(d*_k) - center_k) / s_k)
        p    = share of T* that are >= T

    s_k is the long-run standard deviation of d_k. ``center_k`` decides what the
    null assumes about each strategy:

    - upper: mean(d_k), every strategy is as good as the benchmark (as in White);
    - lower: max(mean(d_k), 0), losing strategies are truly that bad;
    - consistent: mean(d_k), but 0 for strategies that lose so clearly
      (t < -sqrt(2 log log n)) that they cannot be the best.

    Args:
        strategy_returns: returns of ALL the strategies tried (dates x strategies).
        benchmark: benchmark returns on the same dates, or a constant per-period
            return (0 = "better than cash").
        n_boot: number of resampled histories.
        block_length: average block, default the mean of the optimal lengths.
        rng: generator or seed.

    It compares mean returns, not Sharpe ratios: scale strategies to the same
    volatility first if leverage should not matter.
    """
    x, names = _excess_over_benchmark(strategy_returns, benchmark)
    n = len(x)
    if n < 10:
        raise ValueError("need at least 10 dates")
    block = _common_block_length(x, block_length)
    mean = x.mean(axis=0)
    scale = np.sqrt(_long_run_variance(x, block) / n)  # standard error of each mean
    t_stats = mean / scale
    statistic = float(max(t_stats.max(), 0.0))

    clearly_bad = t_stats < -np.sqrt(2.0 * np.log(np.log(n)))
    centers = {
        "lower": np.maximum(mean, 0.0),
        "consistent": np.where(clearly_bad, 0.0, mean),
        "upper": mean,
    }
    boot_means = _bootstrap_means(x, block, n_boot, rng)
    p = {
        name: _p_value(np.maximum(((boot_means - c) / scale).max(axis=1), 0.0), statistic)
        for name, c in centers.items()
    }
    return SPAResult(
        statistic=statistic,
        p_value=p["consistent"],
        p_value_lower=p["lower"],
        p_value_upper=p["upper"],
        best_strategy=names[int(t_stats.argmax())],
        block_length=block,
    )
