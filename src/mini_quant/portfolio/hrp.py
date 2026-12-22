"""Hierarchical Risk Parity (Lopez de Prado, 2016).

"Building Diversified Portfolios that Outperform Out of Sample", Journal of
Portfolio Management. Markowitz treats every asset as a possible substitute for every
other one, and needs to invert the covariance matrix. HRP never inverts it:

1. *Clustering*: build a tree that groups assets that behave alike.
2. *Quasi-diagonalisation*: reorder the assets so that similar ones sit together.
3. *Recursive bisection*: split the ordered list in two halves again and again, and
   share the capital between the halves in inverse proportion to their variance.

It therefore works even when the covariance matrix is singular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

from mini_quant.portfolio._inputs import as_covariance, correlation_from


def hrp_order(cov: pd.DataFrame | np.ndarray) -> list:
    """Asset labels in dendrogram order (steps 1 and 2).

    Formula::

        d_ij     = sqrt((1 - rho_ij) / 2)          0 if rho = 1, 1 if rho = -1
        dtilde_ij = || d_.i - d_.j ||              assets close to the *same* others

    followed by single-linkage clustering on dtilde, as in the paper.
    """
    s, labels = as_covariance(cov)
    return [labels[i] for i in _order(s)]


def hrp_weights(cov: pd.DataFrame | np.ndarray) -> pd.Series:
    """HRP weights: all positive, summing to 1.

    At each split into halves L and R::

        V_L      = u' Sigma_L u,   u = inverse-variance weights within L
        share_L  = V_R / (V_L + V_R)

    The two halves are treated as uncorrelated, which is the approximation that saves us
    from inverting the matrix. If all assets really are uncorrelated, the result is
    exactly the inverse-variance portfolio.
    """
    s, labels = as_covariance(cov)
    weights = np.ones(len(s))
    pending = [_order(s)]
    while pending:
        cluster = pending.pop()
        if len(cluster) < 2:
            continue
        middle = len(cluster) // 2
        left, right = cluster[:middle], cluster[middle:]
        var_left, var_right = _cluster_variance(s, left), _cluster_variance(s, right)
        share_left = var_right / (var_left + var_right)
        weights[left] *= share_left
        weights[right] *= 1.0 - share_left
        pending += [left, right]
    return pd.Series(weights, index=labels)


def _order(s: np.ndarray) -> np.ndarray:
    if len(s) == 1:
        return np.array([0])
    corr, _ = correlation_from(s)
    distance = np.sqrt((1.0 - corr) / 2.0)
    return leaves_list(linkage(pdist(distance), method="single"))


def _cluster_variance(s: np.ndarray, members: np.ndarray) -> float:
    """Variance of the inverse-variance portfolio of a cluster."""
    block = s[np.ix_(members, members)]
    u = 1.0 / np.diag(block)
    u /= u.sum()
    return float(u @ block @ u)
