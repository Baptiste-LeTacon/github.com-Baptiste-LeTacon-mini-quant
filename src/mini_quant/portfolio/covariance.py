"""Covariance estimators.

Portfolio optimisers invert (or lean on) the covariance matrix, so they amplify its
estimation errors. With N assets there are N (N + 1) / 2 entries to estimate from
only T dates: when T is not much larger than N, the sample covariance has
eigenvalues that are too spread out, and an optimiser happily bets on the ones that
are small by accident.

Every estimator here takes *returns* and gives a covariance *per period* (daily
returns give a daily covariance; multiply by 252 to annualize).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from mini_quant.portfolio._inputs import as_covariance, as_returns, correlation_from


def sample_covariance(returns: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Unbiased sample covariance.

    Formula::

        S = (R - mean(R))' (R - mean(R)) / (T - 1)
    """
    x, labels = as_returns(returns)
    x = x - x.mean(axis=0)
    return pd.DataFrame(x.T @ x / (len(x) - 1), index=labels, columns=labels)


def ewma_covariance(returns: pd.DataFrame | np.ndarray, decay: float = 0.94) -> pd.DataFrame:
    """Exponentially weighted covariance (J.P. Morgan RiskMetrics, 1996).

    Formula, with age k = 0 for the latest return::

        S = sum_k w_k r_{T-k} r_{T-k}'      w_k = decay^k / sum_j decay^j

    Recent days weigh more, so the estimate follows volatility clusters. As in
    RiskMetrics the mean is taken as zero: over a few weeks a daily mean is far
    smaller than its own estimation error.

    Args:
        returns: periodic returns, oldest first.
        decay: in (0, 1]. 0.94 is the RiskMetrics daily value; the average age of
            the information is about 1 / (1 - decay) = 17 days.
    """
    if not 0.0 < decay <= 1.0:
        raise ValueError("decay must be in (0, 1]")
    x, labels = as_returns(returns)
    weights = decay ** np.arange(len(x) - 1, -1, -1, dtype=float)
    # Normalise: with a finite history the raw geometric weights sum to less than one.
    weights /= weights.sum()
    return pd.DataFrame((x * weights[:, None]).T @ x, index=labels, columns=labels)


@dataclass(frozen=True)
class ShrinkageResult:
    """Shrunk covariance, with the intensity delta (0 = sample only, 1 = target only)."""

    covariance: pd.DataFrame
    intensity: float
    target: pd.DataFrame


def ledoit_wolf(
    returns: pd.DataFrame | np.ndarray,
    target: Literal["constant_correlation", "identity"] = "constant_correlation",
) -> ShrinkageResult:
    """Ledoit-Wolf linear shrinkage with the data-driven optimal intensity.

    Formula::

        Sigma = delta * F + (1 - delta) * S

    S is unbiased but noisy, the target F is biased but stable. The delta that
    minimises the expected squared Frobenius distance to the truth is estimated as::

        delta = clip((pi - rho) / gamma / T, 0, 1)
        pi    = sum_ij asymptotic variance of sqrt(T) s_ij       (noise in S)
        rho   = sum_ij asymptotic covariance of sqrt(T) f_ij, s_ij
        gamma = || F - S ||^2                                    (error of the target)

    Targets:

    - ``constant_correlation``: sample variances, and the average sample correlation
      for every pair. Ledoit & Wolf (2004), "Honey, I Shrunk the Sample Covariance
      Matrix", Journal of Portfolio Management.
    - ``identity``: average variance times the identity. Ledoit & Wolf (2004), "A
      well-conditioned estimator for large-dimensional covariance matrices",
      Journal of Multivariate Analysis.

    Both papers divide by T rather than T - 1; so do we, to keep their formulas.
    """
    raw, labels = as_returns(returns)
    t, n = raw.shape
    x = raw - raw.mean(axis=0)
    s = x.T @ x / t

    # pi_ij = mean_t (x_it x_jt - s_ij)^2, expanded to avoid a T x N x N array.
    squared = x**2
    pi_matrix = squared.T @ squared / t - s**2

    if target == "constant_correlation":
        if (np.diag(s) <= 0).any():
            raise ValueError("an asset with constant returns has no correlation")
        corr, vol = correlation_from(s)
        mean_corr = (corr.sum() - n) / (n * (n - 1)) if n > 1 else 0.0
        f = mean_corr * np.outer(vol, vol)
        np.fill_diagonal(f, np.diag(s))

        # theta_ij = asymptotic covariance between s_ii and s_ij. It matters because the
        # target is built from the same data as S, so their errors are not independent.
        theta = (x**3).T @ x / t - np.diag(s)[:, None] * s
        np.fill_diagonal(theta, 0.0)
        rho = np.trace(pi_matrix) + mean_corr * np.sum(np.outer(1.0 / vol, vol) * theta)
    elif target == "identity":
        f = np.trace(s) / n * np.eye(n)
        # The average variance is estimated so precisely that the paper neglects its error.
        rho = 0.0
    else:
        raise ValueError(f"unknown shrinkage target: {target!r}")

    gamma = float(np.sum((f - s) ** 2))
    # gamma = 0: the sample already equals the target (one asset, or two assets with
    # constant correlation), so any intensity gives the same matrix.
    at_target = gamma <= 1e-24 * np.sum(s**2)
    intensity = 0.0 if at_target else float(np.clip((pi_matrix.sum() - rho) / gamma / t, 0, 1))

    shrunk = intensity * f + (1.0 - intensity) * s
    return ShrinkageResult(
        covariance=pd.DataFrame(shrunk, index=labels, columns=labels),
        intensity=intensity,
        target=pd.DataFrame(f, index=labels, columns=labels),
    )


def marchenko_pastur_bounds(
    n_assets: int, n_observations: int, variance: float = 1.0
) -> tuple[float, float]:
    """Edges of the eigenvalue spectrum of a pure-noise covariance matrix.

    Formula (Marchenko & Pastur, 1967), with q = N / T::

        lambda_-,+ = variance * (1 -,+ sqrt(q))^2

    Independent assets have true eigenvalues all equal to ``variance``, yet the
    sample ones fill this whole interval. (When N > T there are also N - T exact
    zeros, outside the interval.)
    """
    if n_assets < 1 or n_observations < 1 or variance <= 0:
        raise ValueError("n_assets, n_observations and variance must be positive")
    root_q = np.sqrt(n_assets / n_observations)
    return float(variance * (1 - root_q) ** 2), float(variance * (1 + root_q) ** 2)


@dataclass(frozen=True)
class DenoisedCovariance:
    """Denoised covariance, the noise edge used and how many eigenvalues were kept."""

    covariance: pd.DataFrame
    n_signals: int
    noise_edge: float


def denoise_covariance(returns: pd.DataFrame | np.ndarray) -> DenoisedCovariance:
    """Marchenko-Pastur eigenvalue clipping of the correlation matrix.

    Eigenvalues above the noise edge are kept as signal. Those below cannot be told
    apart from noise, so they are all replaced by their average, which preserves the
    trace. The result is rescaled to a unit diagonal and to the sample volatilities.
    See Laloux, Cizeau, Bouchaud & Potters (1999), "Noise dressing of financial
    correlation matrices", and Lopez de Prado (2020), "Machine Learning for Asset
    Managers", section 2.

    The edge depends on the noise variance, which is below 1 once a strong market
    factor takes its share of the trace. We alternate: average the noise eigenvalues,
    recompute the edge, move eigenvalues now above it to the signal. The signal set
    can only grow, so this stops.

    Note: the edge is an asymptotic limit. In finite samples the largest noise
    eigenvalue lands slightly above it now and then.
    """
    x, labels = as_returns(returns)
    t, n = x.shape
    corr, vol = correlation_from(_covariance_array(x))
    values, vectors = np.linalg.eigh(corr)  # ascending order

    n_noise, edge = n, 0.0
    while n_noise > 0:
        noise_variance = float(values[:n_noise].mean())
        if noise_variance <= 0:  # only the exact zeros of a rank-deficient matrix are left
            break
        edge = marchenko_pastur_bounds(n, t, noise_variance)[1]
        still_noise = int(np.sum(values[:n_noise] <= edge))
        if still_noise == n_noise:
            break
        n_noise = still_noise

    cleaned = values.copy()
    if n_noise > 0:
        cleaned[:n_noise] = values[:n_noise].mean()
    denoised = (vectors * cleaned) @ vectors.T
    # Clipping moves the diagonal slightly away from 1: turn it back into a correlation.
    denoised, _ = correlation_from(denoised)
    cov = denoised * np.outer(vol, vol)
    return DenoisedCovariance(
        covariance=pd.DataFrame((cov + cov.T) / 2.0, index=labels, columns=labels),
        n_signals=n - n_noise,
        noise_edge=edge,
    )


def condition_number(cov: pd.DataFrame | np.ndarray) -> float:
    """Largest over smallest eigenvalue: how much inversion amplifies errors.

    1 is a multiple of the identity; infinity means the matrix is singular.
    """
    s, _ = as_covariance(cov)
    values = np.linalg.eigvalsh(s)
    # Below this level an eigenvalue is indistinguishable from a rounded zero.
    if values[0] <= len(values) * np.finfo(float).eps * values[-1]:
        return float("inf")
    return float(values[-1] / values[0])


def _covariance_array(x: np.ndarray) -> np.ndarray:
    centred = x - x.mean(axis=0)
    s = centred.T @ centred / (len(x) - 1)
    if (np.diag(s) <= 0).any():
        raise ValueError("an asset with constant returns has no correlation")
    return s
