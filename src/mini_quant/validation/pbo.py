"""Probability of Backtest Overfitting (PBO).

Question: when I keep the strategy with the best backtest, how often does it end
up in the bottom half of the candidates on data that did not choose it?

Combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de Prado and
Zhu 2017) answers by replaying the selection thousands of times:

1. Cut the history into S blocks of consecutive dates.
2. Choose S/2 blocks as in-sample (IS); the other S/2 are out-of-sample (OOS).
3. Keep the trial with the best IS Sharpe and find its OOS rank among all trials.
4. Repeat for every possible choice of blocks (12 870 for S = 16).

PBO is the share of choices in which the winner is at or below the OOS median.
Near 0.5 the selection is worthless (a coin flip); near 0 it finds something real.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from mini_quant.validation._inputs import ReturnMatrix, clean_matrix

_CHUNK = 2048  # combinations processed at once, to bound memory with many trials


@dataclass(frozen=True)
class PBOResult:
    """Arrays have one entry per combination. Sharpe ratios are per period."""

    pbo: float  # share of combinations with logit <= 0
    logits: np.ndarray  # log(w / (1 - w)), w = relative OOS rank of the IS winner
    best_trial: np.ndarray  # column position of the IS winner
    is_sharpe_per_period: np.ndarray  # IS Sharpe of the IS winner
    oos_sharpe_per_period: np.ndarray  # OOS Sharpe of the same trial
    degradation_slope: float  # slope of OOS Sharpe on IS Sharpe, NaN if undefined
    degradation_intercept: float
    prob_oos_loss: float  # share of combinations where the winner loses money OOS
    trial_names: pd.Index

    def selection_frequency(self) -> pd.Series:
        """How often each trial wins IS. One dominant trial means a stable choice."""
        counts = np.bincount(self.best_trial, minlength=len(self.trial_names))
        freq = pd.Series(counts / len(self.best_trial), index=self.trial_names)
        return freq.sort_values(ascending=False)


def _sharpe_from_sums(
    count: np.ndarray, total: np.ndarray, squares: np.ndarray, mean: np.ndarray, floor: np.ndarray
) -> np.ndarray:
    """Per-period Sharpe from the count, sum and sum of squares of centered returns."""
    variance = (squares - total**2 / count) / (count - 1)
    average = total / count + mean  # undo the centering
    # A strategy that sat in cash during the whole half has no volatility. It earned
    # nothing, so we score it 0 rather than NaN, which would break the ranking.
    flat = variance <= floor
    return np.where(flat, 0.0, average / np.sqrt(np.where(flat, 1.0, variance)))


def probability_of_backtest_overfitting(
    trial_returns: ReturnMatrix, n_splits: int = 16
) -> PBOResult:
    """Run combinatorially symmetric cross-validation on a (dates x trials) table.

    Formula::

        w     = OOS rank of the IS winner / (N + 1)     1 = worst, N = best
        logit = log(w / (1 - w))
        PBO   = share of combinations with logit <= 0

    Args:
        trial_returns: returns of ALL trials on the same dates. Leaving out the
            bad ones makes the PBO meaningless.
        n_splits: number of blocks S, even. More blocks give more combinations but
            shorter blocks, which cut autocorrelated returns in more places.

    Two cautions:

    - The combinations share the same data, so they are not independent: one PBO is
      a noisy number. On pure noise it averages 0.5, but a single run is often far away.
    - PBO judges the SELECTION, not the profit. If every candidate is equally good,
      choosing is a coin flip and the PBO is near 0.5 although all make money. The
      degradation slope is also often negative on noise. Read ``prob_oos_loss`` too.
    """
    x, names = clean_matrix(trial_returns, min_trials=2)
    if n_splits < 2 or n_splits % 2:
        raise ValueError("n_splits must be an even number >= 2")
    if n_splits > 20:
        raise ValueError("n_splits above 20 means more than 184 756 combinations")
    n_obs, n_trials = x.shape
    if n_obs < 2 * n_splits:
        raise ValueError(f"need at least 2 dates per block: {2 * n_splits}, got {n_obs}")

    # A Sharpe ratio only needs a count, a sum and a sum of squares, and those add up
    # across blocks. So each block is summarized once and never read again. Centering
    # first avoids subtracting two nearly equal numbers in the variance.
    mean = x.mean(axis=0)
    centered = x - mean
    # array_split allows blocks that differ by one date, so no data is thrown away.
    blocks = np.array_split(np.arange(n_obs), n_splits)
    block_count = np.array([len(b) for b in blocks], dtype=float)
    block_sum = np.array([centered[b].sum(axis=0) for b in blocks])
    block_squares = np.array([(centered[b] ** 2).sum(axis=0) for b in blocks])
    floor = 1e-10 * centered.var(axis=0)

    chosen = np.array(list(combinations(range(n_splits), n_splits // 2)))
    mask = np.zeros((len(chosen), n_splits))
    np.put_along_axis(mask, chosen, 1.0, axis=1)

    best = np.empty(len(mask), dtype=int)
    is_best, oos_best, rank = (np.empty(len(mask)) for _ in range(3))
    for start in range(0, len(mask), _CHUNK):
        part = slice(start, start + _CHUNK)
        # One row per combination, one column per trial. OOS uses the other blocks.
        is_sharpe, oos_sharpe = (
            _sharpe_from_sums(
                (m @ block_count)[:, None], m @ block_sum, m @ block_squares, mean, floor
            )
            for m in (mask[part], 1.0 - mask[part])
        )
        rows = np.arange(len(is_sharpe))
        winner = is_sharpe.argmax(axis=1)
        own = oos_sharpe[rows, winner]
        best[part] = winner
        is_best[part] = is_sharpe[rows, winner]
        oos_best[part] = own
        # Average rank among ties: 1 + (number below) + (number of other equals) / 2.
        below = (oos_sharpe < own[:, None]).sum(axis=1)
        equal = (oos_sharpe == own[:, None]).sum(axis=1) - 1
        rank[part] = 1 + below + equal / 2

    w = rank / (n_trials + 1)  # + 1 keeps the logit finite
    logits = np.log(w / (1 - w))

    slope = intercept = float("nan")
    if np.ptp(is_best) > 1e-12:
        slope, intercept = (float(c) for c in np.polyfit(is_best, oos_best, 1))

    return PBOResult(
        # The tolerance makes an exact median rank count as "not above the median".
        pbo=float(np.mean(logits <= 1e-12)),
        logits=logits,
        best_trial=best,
        is_sharpe_per_period=is_best,
        oos_sharpe_per_period=oos_best,
        degradation_slope=slope,
        degradation_intercept=intercept,
        prob_oos_loss=float(np.mean(oos_best < 0)),
        trial_names=names,
    )
