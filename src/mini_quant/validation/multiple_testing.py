"""Multiple testing: correct p-values, and Sharpe ratios, for the number of tries.

Test 20 worthless strategies at the 5% level and one of them will look significant
on average. Two kinds of protection:

- family-wise error (Bonferroni, Holm 1979): bound the chance of even ONE false
  discovery. Strict.
- false discovery rate (Benjamini & Hochberg 1995): bound the expected SHARE of
  false discoveries among those kept. More permissive, useful to screen many ideas.

An adjusted p-value is compared directly with the usual threshold: keep the
strategy if it is <= 0.05.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats


def _check_p_values(p_values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("p_values must be a non-empty 1-D sequence")
    if not ((p >= 0) & (p <= 1)).all():  # also False for NaN
        raise ValueError("p_values must be between 0 and 1")
    return p


def bonferroni(p_values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    """Bonferroni: p_adjusted = min(1, m * p) with m tests. Valid under any dependence."""
    p = _check_p_values(p_values)
    return np.minimum(1.0, len(p) * p)


def holm(p_values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    """Holm (1979): same guarantee as Bonferroni, never less powerful.

    Formula, with p sorted from smallest to largest::

        p_adjusted_(i) = max over j <= i of min(1, (m - j + 1) * p_(j))
    """
    p = _check_p_values(p_values)
    order = np.argsort(p)
    stepped = (len(p) - np.arange(len(p))) * p[order]
    adjusted = np.empty_like(p)
    # The running maximum keeps the adjusted p-values in the original order.
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(stepped))
    return adjusted


def benjamini_hochberg(p_values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    """Benjamini & Hochberg (1995): control the false discovery rate.

    Formula, with p sorted from smallest to largest::

        p_adjusted_(i) = min over j >= i of min(1, m / j * p_(j))

    Guaranteed for independent or positively dependent tests, which is the usual
    case for variants of one strategy.
    """
    p = _check_p_values(p_values)
    order = np.argsort(p)
    stepped = len(p) / np.arange(1, len(p) + 1) * p[order]
    adjusted = np.empty_like(p)
    # Running minimum starting from the largest p-value.
    adjusted[order] = np.minimum(1.0, np.minimum.accumulate(stepped[::-1])[::-1])
    return adjusted


_METHODS = {"bonferroni": bonferroni, "holm": holm, "bh": benjamini_hochberg}


def haircut_sharpe(
    sharpes_per_period: Sequence[float] | np.ndarray | pd.Series,
    n_obs: int,
    method: str = "holm",
    n_trials: int | None = None,
) -> pd.DataFrame:
    """Shrink Sharpe ratios according to the number of tests (idea of Harvey & Liu 2015).

    Formula::

        t          = SR * sqrt(n_obs)
        p          = 2 * (1 - Phi(|t|))                two-sided
        p_adjusted = correction(p)
        haircut SR = sign(SR) * Phi^-1(1 - p_adjusted / 2) / sqrt(n_obs)

    In words: the Sharpe ratio that would have the same significance if it had been
    the only test. Example: an annual Sharpe of 0.75 over 20 years of monthly data
    has p = 0.0008. After 200 trials Bonferroni gives p = 0.16, an annual Sharpe of
    only 0.31: a haircut of 58%.

    Args:
        sharpes_per_period: PER-PERIOD Sharpe ratios of all trials (annual / sqrt(252)
            for daily data). An index, if any, is kept.
        n_obs: number of returns behind each Sharpe ratio.
        method: "bonferroni", "holm" or "bh".
        n_trials: total number of trials when only some Sharpe ratios are at hand.
            Bonferroni only, since the other methods need every p-value.

    Returns:
        A frame with columns ``sharpe_per_period``, ``p_value``, ``p_adjusted``,
        ``haircut_sharpe_per_period`` and ``haircut`` (0 = untouched, 1 = nothing left).

    Assumes independent, roughly normal returns. The test is two-sided as in the
    paper, so a very negative Sharpe also counts as a "discovery".
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {sorted(_METHODS)}")
    if n_obs < 2:
        raise ValueError("n_obs must be at least 2")
    sharpe = pd.Series(sharpes_per_period, dtype=float)
    if sharpe.empty or not np.isfinite(sharpe).all():
        raise ValueError("Sharpe ratios must be finite and non-empty")

    t = np.abs(sharpe.to_numpy()) * np.sqrt(n_obs)
    p = 2.0 * stats.norm.sf(t)  # sf keeps precision where 1 - cdf would round to 0
    if n_trials is None:
        adjusted = _METHODS[method](p)
    elif method != "bonferroni":
        raise ValueError("n_trials only makes sense with method='bonferroni'")
    elif n_trials < len(sharpe):
        raise ValueError("n_trials cannot be smaller than the number of Sharpe ratios")
    else:
        adjusted = np.minimum(1.0, n_trials * p)

    # Beyond t = 38 the p-value underflows to 0; such a Sharpe needs no haircut.
    t_adjusted = np.where(adjusted > 0, stats.norm.isf(adjusted / 2.0), t)
    # isf(sf(t)) may exceed t by rounding, and a haircut is never negative.
    t_adjusted = np.minimum(t_adjusted, t)
    shrink = np.divide(t_adjusted, t, out=np.zeros_like(t), where=t > 0)
    return pd.DataFrame(
        {
            "sharpe_per_period": sharpe,
            "p_value": p,
            "p_adjusted": adjusted,
            "haircut_sharpe_per_period": sharpe * shrink,
            "haircut": 1.0 - shrink,
        },
        index=sharpe.index,
    )
