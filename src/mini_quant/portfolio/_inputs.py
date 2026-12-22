"""Input checks shared by the portfolio modules.

Every public function accepts either a labelled pandas object or a plain numpy
array. These helpers turn both into a validated array plus its asset labels, so
the maths below them can stay label-free.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def as_returns(returns: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, pd.Index]:
    """Validate a returns matrix (dates as rows, assets as columns)."""
    frame = pd.DataFrame(returns, dtype=float)
    x = frame.to_numpy()
    if x.shape[0] < 2 or x.shape[1] < 1:
        raise ValueError("returns needs at least two rows and one column")
    # Dropping rows silently would change the sample; the caller must decide how.
    if not np.isfinite(x).all():
        raise ValueError("returns contains missing or infinite values")
    return x, frame.columns


def as_covariance(cov: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, pd.Index]:
    """Validate a covariance matrix: square, finite, symmetric, positive variances."""
    frame = pd.DataFrame(cov, dtype=float)
    s = frame.to_numpy()
    if s.shape[0] != s.shape[1] or s.shape[0] == 0:
        raise ValueError(f"covariance must be square and non-empty, got shape {s.shape}")
    if not np.isfinite(s).all():
        raise ValueError("covariance contains missing or infinite values")
    if not np.allclose(s, s.T, rtol=1e-8, atol=1e-12 * np.abs(s).max()):
        raise ValueError("covariance must be symmetric")
    if isinstance(cov, pd.DataFrame) and not cov.index.equals(cov.columns):
        raise ValueError("covariance must have the same labels on its rows and columns")
    if (np.diag(s) <= 0).any():
        raise ValueError("every variance must be strictly positive")
    # Remove the last-digit asymmetry left by floating point products.
    return (s + s.T) / 2.0, frame.columns


def as_vector(
    values: pd.Series | np.ndarray | list[float], labels: pd.Index, name: str
) -> np.ndarray:
    """Validate one number per asset. A labelled Series is aligned on ``labels``."""
    if isinstance(values, pd.Series) and not values.index.equals(labels):
        # Aligning by position would silently give an asset its neighbour's value.
        if not values.index.is_unique or set(values.index) != set(labels):
            raise ValueError(f"{name} and covariance must have the same asset labels")
        values = values.reindex(labels)
    v = np.asarray(values, dtype=float)
    if v.shape != (len(labels),):
        raise ValueError(f"{name} must have one value per asset ({len(labels)}), got {v.shape}")
    if not np.isfinite(v).all():
        raise ValueError(f"{name} contains missing or infinite values")
    return v


def correlation_from(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a covariance array into (correlation, volatilities)."""
    vol = np.sqrt(np.diag(s))
    corr = s / np.outer(vol, vol)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0), vol


def require_positive_definite(s: np.ndarray) -> None:
    """Raise if the matrix cannot be inverted safely (judged on the correlation scale)."""
    corr, _ = correlation_from(s)
    if np.linalg.eigvalsh(corr)[0] < 1e-12 * len(corr):
        raise ValueError(
            "covariance is singular or not positive definite; use a shrinkage estimator "
            "or more observations"
        )
