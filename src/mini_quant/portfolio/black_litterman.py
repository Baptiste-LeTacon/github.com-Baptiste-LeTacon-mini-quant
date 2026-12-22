"""Black-Litterman expected returns (Black & Litterman, 1992).

Mean-variance optimisers are very sensitive to expected returns, and historical means
are terrible forecasts. Black-Litterman starts from a neutral prior instead: the returns
that would make today's market portfolio optimal. It then moves them towards the
investor's views, only as far as the confidence in each view justifies.

Formulas follow He & Litterman (1999), "The Intuition Behind Black-Litterman Model
Portfolios". All returns are *excess* returns over the risk-free rate.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini_quant.portfolio._inputs import as_covariance, as_vector


def implied_returns(
    cov: pd.DataFrame | np.ndarray,
    market_weights: pd.Series | np.ndarray | list[float],
    risk_aversion: float = 2.5,
) -> pd.Series:
    """Equilibrium excess returns, by reverse optimisation.

    Formula::

        pi = risk_aversion * Sigma * w_market

    This is the first-order condition of ``max w'pi - risk_aversion / 2 w'Sigma w``,
    read backwards: which returns make the market portfolio the best choice?
    2.5 is the risk aversion used by He & Litterman for annual figures.
    """
    if not risk_aversion > 0:
        raise ValueError("risk_aversion must be positive")
    s, labels = as_covariance(cov)
    w = as_vector(market_weights, labels, "market_weights")
    return pd.Series(risk_aversion * s @ w, index=labels)


@dataclass(frozen=True)
class View:
    """One opinion on the return of a portfolio.

    Examples::

        View({"AAPL": 1.0}, 0.10)                               AAPL earns 10%
        View({"AAPL": 1.0, "MSFT": -1.0}, 0.02, confidence=0.8) AAPL beats MSFT by 2%

    Args:
        portfolio: weight of each asset in the view; the others are 0.
        expected_return: excess return of that portfolio, same period as the covariance.
        confidence: from 0 (ignore the view) to 1 (certain). For a single view, it is the
            fraction of the way that the posterior moves from the prior to the view.
    """

    portfolio: Mapping[Hashable, float]
    expected_return: float
    confidence: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if not np.isfinite(self.expected_return):
            raise ValueError("expected_return must be finite")
        if not any(weight != 0 for weight in self.portfolio.values()):
            raise ValueError("a view needs at least one asset with a non-zero weight")


@dataclass(frozen=True)
class BlackLittermanResult:
    """Posterior expected returns, and posterior covariance of returns."""

    expected_returns: pd.Series
    covariance: pd.DataFrame


def black_litterman_posterior(
    cov: pd.DataFrame | np.ndarray,
    prior: pd.Series | np.ndarray | list[float],
    views: Sequence[View] = (),
    tau: float = 0.05,
) -> BlackLittermanResult:
    """Combine a prior with views by Bayes' rule.

    The prior says mu ~ N(pi, tau Sigma); the views say P mu ~ N(q, Omega). Then::

        G         = tau Sigma P' inv(P tau Sigma P' + Omega)
        mu_post   = pi + G (q - P pi)
        M         = tau Sigma - G P tau Sigma          uncertainty left about mu
        cov_post  = Sigma + M                          uncertainty about future returns

    The uncertainty of view k comes from its confidence c_k::

        Omega_kk = (1 - c_k) / c_k * (P tau Sigma P')_kk

    so that c = 0.5 gives the usual He-Litterman choice, and c = 1 forces the view. This
    has the same aim as Idzorek (2005): a confidence that can be stated as a percentage.
    With several overlapping views, "fraction of the way" holds for each view on its own,
    not for all of them jointly.

    Args:
        cov: covariance of returns.
        prior: prior excess returns, typically from ``implied_returns``.
        views: opinions; without any, the posterior returns equal the prior.
        tau: uncertainty of the prior mean, a small number such as 1 / T.

    Raises:
        ValueError: for unknown assets, or when certain views repeat or contradict
            each other.
    """
    if not tau > 0:
        raise ValueError("tau must be positive")
    s, labels = as_covariance(cov)
    pi = as_vector(prior, labels, "prior")
    prior_cov = tau * s

    # Zero confidence means infinite uncertainty: the view carries no information.
    active = [view for view in views if view.confidence > 0]
    p = np.zeros((len(active), len(s)))
    for row, view in enumerate(active):
        for asset, weight in view.portfolio.items():
            if asset not in labels:
                raise ValueError(f"view on an unknown asset: {asset!r}")
            p[row, labels.get_loc(asset)] = weight

    mean, uncertainty = pi, prior_cov
    if active:
        q = np.array([view.expected_return for view in active])
        c = np.array([view.confidence for view in active])
        view_cov = p @ prior_cov @ p.T
        spread = np.diag(view_cov)
        if (spread <= 0).any():
            raise ValueError("a view must be on a portfolio with positive variance")
        total = view_cov + np.diag((1.0 - c) / c * spread)
        scale = np.sqrt(np.diag(total))
        if np.linalg.eigvalsh(total / np.outer(scale, scale))[0] < 1e-12:
            raise ValueError("fully confident views are redundant or contradictory")
        gain = np.linalg.solve(total, p @ prior_cov).T
        mean = pi + gain @ (q - p @ pi)
        uncertainty = prior_cov - gain @ p @ prior_cov
        uncertainty = (uncertainty + uncertainty.T) / 2.0

    return BlackLittermanResult(
        expected_returns=pd.Series(mean, index=labels),
        covariance=pd.DataFrame(s + uncertainty, index=labels, columns=labels),
    )
