"""Stylized facts: what real returns look like, and how to measure it.

Cont (2001) lists the properties shared by most financial return series. A good
simulator should reproduce them, and a Gaussian random walk does not:

- returns are almost uncorrelated, but absolute returns are correlated for a long
  time (volatility clustering);
- tails are fat, and become closer to Gaussian over longer horizons;
- at very high frequency, prices bounce between bid and ask, so the measured
  volatility depends on the sampling interval (signature plot).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StylizedFacts:
    """Summary returned by :func:`stylized_facts`.

    Attributes:
        acf_returns: autocorrelation of returns, indexed by lag.
        acf_abs_returns: autocorrelation of absolute returns, indexed by lag.
        excess_kurtosis: excess kurtosis indexed by horizon (0 for a Gaussian).
        tail_index: Hill estimate on absolute returns.
    """

    acf_returns: pd.Series
    acf_abs_returns: pd.Series
    excess_kurtosis: pd.Series
    tail_index: float


def _clean(values: pd.Series | np.ndarray, minimum: int) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("expected a 1-D series")
    x = x[~np.isnan(x)]
    if len(x) < minimum:
        raise ValueError(f"need at least {minimum} observations, got {len(x)}")
    return x


def autocorrelation(values: pd.Series | np.ndarray, max_lag: int = 20) -> pd.Series:
    """Sample autocorrelation for lags 1 to ``max_lag``.

    For independent data, about 95% of the values fall within +/- 1.96 / sqrt(n).
    """
    if max_lag < 1:
        raise ValueError(f"max_lag must be >= 1, got {max_lag}")
    x = _clean(values, max_lag + 2)
    x = x - x.mean()
    total = np.dot(x, x)
    lags = pd.RangeIndex(1, max_lag + 1, name="lag")
    if total == 0:
        return pd.Series(np.nan, index=lags)  # constant series: undefined
    # Dividing by the full sum of squares (not by n - lag terms) is the usual
    # estimator: slightly biased towards 0, but it always stays in [-1, 1].
    return pd.Series([np.dot(x[lag:], x[:-lag]) / total for lag in lags], index=lags)


def kurtosis_by_horizon(
    returns: pd.Series | np.ndarray, horizons: Sequence[int] = (1, 5, 20)
) -> pd.Series:
    """Excess kurtosis of returns summed over non-overlapping blocks.

    Log returns add up over time; for simple returns this is an approximation.
    With independent returns the value falls as 1 / horizon. Volatility clustering
    makes the decrease slower.
    """
    if len(horizons) == 0 or min(horizons) < 1:
        raise ValueError("horizons must be integers >= 1")
    x = _clean(returns, 4 * max(horizons))
    result = {}
    for h in horizons:
        n_blocks = len(x) // h
        block = x[: n_blocks * h].reshape(n_blocks, h).sum(axis=1)
        centred = block - block.mean()
        variance = np.mean(centred**2)
        result[h] = np.mean(centred**4) / variance**2 - 3.0 if variance > 0 else np.nan
    return pd.Series(result, dtype=float).rename_axis("horizon")


def hill_tail_index(values: pd.Series | np.ndarray, tail_fraction: float = 0.05) -> float:
    """Tail index of |values| (Hill, 1975).

    If P(|X| > x) decreases as x ** (-a), then with the k largest observations::

        1 / a = mean over the k largest of ln(X_i / X_(k+1))

    Smaller means fatter tails, and moments of order >= a are infinite. Daily stock
    returns are often found near 3. The estimate depends on ``tail_fraction``: too
    large leaves the tail, too small is noisy (relative error about 1 / sqrt(k)).

    The values are not centred, so remove a large mean first if there is one.
    """
    if not 0 < tail_fraction < 1:
        raise ValueError(f"tail_fraction must be in (0, 1), got {tail_fraction}")
    x = np.sort(np.abs(_clean(values, 10)))[::-1]
    k = max(2, int(tail_fraction * len(x)))
    if k >= len(x) or x[k] <= 0:
        raise ValueError("not enough non-zero values in the tail")
    mean_log = float(np.mean(np.log(x[:k] / x[k])))
    return 1.0 / mean_log if mean_log > 0 else float("inf")


def signature_plot(
    prices: pd.Series | np.ndarray, intervals: Sequence[int] = (1, 2, 5, 10, 20, 50)
) -> pd.Series:
    """Realised volatility per sqrt(step), as a function of the sampling interval.

    Formula::

        variance(m)   = mean over t of (p_{t+m} - p_t)^2 / m
        volatility(m) = sqrt(variance(m))

    Flat for a random walk. Bid-ask bounce adds the same error to each sampled
    price whatever m, so it inflates the small intervals (Andersen, Bollerslev,
    Diebold & Labys, 2000).

    Pass log prices for a relative volatility, or prices for one in price units.
    All the starting points are used (overlapping windows) to reduce the noise.
    NaN prices (for instance an empty book) are dropped: use this on series where
    they are rare.
    """
    if len(intervals) == 0 or min(intervals) < 1:
        raise ValueError("intervals must be integers >= 1")
    p = _clean(prices, max(intervals) + 1)
    volatility = {m: float(np.sqrt(np.mean((p[m:] - p[:-m]) ** 2) / m)) for m in intervals}
    return pd.Series(volatility, dtype=float).rename_axis("interval")


def spread_distribution(spreads: pd.Series | np.ndarray) -> pd.Series:
    """Fraction of the samples at each spread, in ticks (NaN = one empty side, ignored)."""
    ticks, counts = np.unique(_clean(spreads, 1), return_counts=True)
    return pd.Series(counts / counts.sum(), index=pd.Index(ticks, name="spread"))


def stylized_facts(
    returns: pd.Series | np.ndarray,
    max_lag: int = 20,
    horizons: Sequence[int] = (1, 5, 20),
    tail_fraction: float = 0.05,
) -> StylizedFacts:
    """Compute all the return-based statistics at once."""
    x = _clean(returns, max_lag + 2)
    return StylizedFacts(
        acf_returns=autocorrelation(x, max_lag),
        acf_abs_returns=autocorrelation(np.abs(x), max_lag),
        excess_kurtosis=kurtosis_by_horizon(x, horizons),
        tail_index=hill_tail_index(x, tail_fraction),
    )
