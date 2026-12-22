"""Input checks shared by the validation modules."""

from __future__ import annotations

import numpy as np
import pandas as pd

ReturnSeries = pd.Series | np.ndarray
ReturnMatrix = pd.DataFrame | np.ndarray


def clean_series(returns: ReturnSeries, min_obs: int = 2) -> np.ndarray:
    """1-D float array without NaN (a missing return carries no information)."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"expected a 1-D series of returns, got shape {x.shape}")
    x = x[~np.isnan(x)]
    if not np.isfinite(x).all():
        raise ValueError("returns must be finite")
    if len(x) < min_obs:
        raise ValueError(f"need at least {min_obs} returns, got {len(x)}")
    return x


def clean_matrix(returns: ReturnMatrix, min_trials: int = 1) -> tuple[np.ndarray, pd.Index]:
    """(dates x trials) float array and the trial names.

    NaN is refused, not dropped: every trial must cover the same dates for a
    comparison to be fair, and only the caller knows whether a missing return
    means "no position" (0) or "no data" (cut the date).
    """
    frame = pd.DataFrame(returns)
    x = frame.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("trial returns must be finite: fill or drop missing values first")
    if x.shape[0] < 2 or x.shape[1] < min_trials:
        raise ValueError(f"need at least 2 dates and {min_trials} trial(s), got shape {x.shape}")
    # A constant column has no volatility, so no Sharpe ratio, correlation or t-stat.
    flat = np.ptp(x, axis=0) <= 1e-12
    if flat.any():
        names = list(frame.columns[flat][:5])
        raise ValueError(f"trials with constant returns (they never traded?): {names}")
    return x, frame.columns


def as_generator(rng: np.random.Generator | int | None) -> np.random.Generator:
    """Accept a Generator, a seed, or None (fresh, not reproducible)."""
    return np.random.default_rng(rng)
