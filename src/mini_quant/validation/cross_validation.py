"""Cross-validation without leakage for financial labels.

Ordinary k-fold leaks in finance. If the label of day t is the return over the
next 10 days, a training label of day t - 3 contains returns that also belong to
the test period. Two fixes from Lopez de Prado (2018, chapters 7 and 12):

    train train train [purge]  TEST TEST TEST  [label tail][embargo] train train

- purge: drop training samples whose label window overlaps a test label window;
- embargo: also drop some samples right after the test, because features such as
  moving averages still remember it.

Combinatorial purged cross-validation holds out several groups at a time, which
gives many out-of-sample backtest paths instead of a single one.

Label windows are closed intervals [start, end] in row positions. With
``label_horizon=h`` the label of row t covers rows t to t + h; 0 means that the
label only uses its own row.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd


def label_end_positions(label_end: pd.Series) -> np.ndarray:
    """Convert label end times into row positions.

    Args:
        label_end: for each sample, its start time in the index (sorted) and the time
            at which its label is known in the values, e.g. the exit of a trade.

    Returns:
        For each sample, the position of the last sample starting at or before that time.
    """
    if not label_end.index.is_monotonic_increasing or not label_end.index.is_unique:
        raise ValueError("samples must be sorted by start time, without duplicates")
    if label_end.isna().any():
        raise ValueError("label end times must not be missing")
    ends = label_end.index.searchsorted(pd.Index(label_end), side="right") - 1
    if (ends < np.arange(len(label_end))).any():
        raise ValueError("a label cannot end before it starts")
    return ends


def _purged_train(n: int, groups: list[np.ndarray], ends: np.ndarray, embargo: int) -> np.ndarray:
    """Positions that can train a model tested on ``groups`` (consecutive rows each)."""
    position = np.arange(n)
    keep = np.ones(n, dtype=bool)
    for group in groups:
        first, last = group[0], ends[group].max()  # rows touched by the test labels
        # Closed intervals [i, end_i] and [first, last + embargo] intersect. This also
        # removes the test rows themselves.
        keep &= ~((position <= last + embargo) & (ends >= first))
    return position[keep]


def _resolve(
    n_samples: int, n_groups: int, horizon: int, label_end: pd.Series | None
) -> tuple[list[np.ndarray], np.ndarray]:
    if n_samples < n_groups:
        raise ValueError(f"cannot cut {n_samples} samples into {n_groups} groups")
    if label_end is None:
        ends = np.minimum(np.arange(n_samples) + horizon, n_samples - 1)
    else:
        if horizon:
            raise ValueError("use either label_horizon or label_end, not both")
        if len(label_end) != n_samples:
            raise ValueError("label_end must have one entry per sample")
        ends = label_end_positions(label_end)
    return np.array_split(np.arange(n_samples), n_groups), ends


def _check_gaps(label_horizon: int, embargo: int) -> None:
    if label_horizon < 0 or embargo < 0:
        raise ValueError("label_horizon and embargo must be >= 0")


@dataclass(frozen=True)
class PurgedKFold:
    """K-fold with consecutive test folds, purging and embargo (Lopez de Prado 2018).

    Example::

        cv = PurgedKFold(n_splits=5, label_horizon=10, embargo=5)
        for train, test in cv.split(len(X)):
            model.fit(X.iloc[train], y.iloc[train])

    Args:
        n_splits: number of folds.
        label_horizon: rows covered by each label after its own row.
        embargo: extra rows dropped after the end of the test labels.

    Training rows may lie AFTER the test fold. This estimates how well a model
    generalizes; it does not simulate live trading, which is what ``walk_forward`` does.
    """

    n_splits: int = 5
    label_horizon: int = 0
    embargo: int = 0

    def __post_init__(self) -> None:
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        _check_gaps(self.label_horizon, self.embargo)

    def split(
        self, n_samples: int, label_end: pd.Series | None = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train positions, test positions) for each fold.

        ``label_end`` replaces ``label_horizon`` when labels have varying lengths.
        """
        folds, ends = _resolve(n_samples, self.n_splits, self.label_horizon, label_end)
        for fold in folds:
            yield _purged_train(n_samples, [fold], ends, self.embargo), fold


@dataclass(frozen=True)
class CombinatorialPurgedCV:
    """Combinatorial purged cross-validation, CPCV (Lopez de Prado 2018, chapter 12).

    The rows are cut into N groups and every choice of k test groups is one split::

        number of splits = C(N, k)
        number of paths  = C(N, k) * k / N = C(N - 1, k - 1)

    Example: N = 6 and k = 2 give 15 splits and 5 full out-of-sample paths, hence 5
    Sharpe ratios instead of one. The paths share data, so they are not independent.
    """

    n_groups: int = 6
    n_test_groups: int = 2
    label_horizon: int = 0
    embargo: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.n_test_groups < self.n_groups:
            raise ValueError("need 1 <= n_test_groups < n_groups")
        _check_gaps(self.label_horizon, self.embargo)

    @property
    def n_splits(self) -> int:
        return comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        return comb(self.n_groups - 1, self.n_test_groups - 1)

    def test_groups(self) -> list[tuple[int, ...]]:
        """The groups held out by each split, in the order of ``split``."""
        return list(combinations(range(self.n_groups), self.n_test_groups))

    def split(
        self, n_samples: int, label_end: pd.Series | None = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train positions, test positions) for each choice of test groups."""
        groups, ends = _resolve(n_samples, self.n_groups, self.label_horizon, label_end)
        for chosen in self.test_groups():
            test = [groups[g] for g in chosen]
            yield _purged_train(n_samples, test, ends, self.embargo), np.concatenate(test)

    def backtest_paths(self) -> np.ndarray:
        """Which split predicts each group of each path, shape (n_paths, n_groups).

        ``paths[p, g] = s`` means: on path p, take the predictions for group g from
        split s. Each prediction of each split is used exactly once.
        """
        in_test = np.zeros((self.n_splits, self.n_groups), dtype=bool)
        for s, chosen in enumerate(self.test_groups()):
            in_test[s, list(chosen)] = True
        return np.column_stack([np.flatnonzero(in_test[:, g]) for g in range(self.n_groups)])
