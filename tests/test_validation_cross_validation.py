from math import comb

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mini_quant.validation import CombinatorialPurgedCV, PurgedKFold, label_end_positions


def runs(positions: np.ndarray) -> list[np.ndarray]:
    """Cut sorted positions into runs of consecutive rows."""
    return np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1)


def expected_train(n: int, test: np.ndarray, ends: np.ndarray, embargo: int) -> list[int]:
    """Definition of purging and embargo, one pair of labels at a time."""
    train = []
    for i in range(n):
        overlap = any(i <= ends[j] and j <= ends[i] for j in test)
        embargoed = any(r[-1] < i <= ends[r].max() + embargo for r in runs(test))
        if not overlap and not embargoed:
            train.append(i)
    return train


@settings(max_examples=60, deadline=None)
@given(
    n=st.integers(12, 60),
    k=st.integers(1, 3),
    embargo=st.integers(0, 6),
    lengths=st.lists(st.integers(0, 12), min_size=60, max_size=60),
)
def test_train_is_exactly_what_the_definition_allows(n, k, embargo, lengths):
    # Labels of irregular length, including some that end long after their neighbours.
    ends = np.minimum(np.arange(n) + lengths[:n], n - 1)
    label_end = pd.Series(ends, index=np.arange(n))
    for train, test in CombinatorialPurgedCV(5, k, embargo=embargo).split(n, label_end):
        assert train.tolist() == expected_train(n, test, ends, embargo)


def test_kfold_by_hand():
    # 20 rows, folds of 5, labels lasting 2 more rows, embargo of 1.
    # Fold 5..9: its labels reach row 11, the embargo row 12. Rows 3 and 4 have labels
    # reaching row 5 or more. What is left: 0..2 and 13..19.
    cv = PurgedKFold(n_splits=4, label_horizon=2, embargo=1)
    train, test = list(cv.split(20))[1]
    assert test.tolist() == [5, 6, 7, 8, 9]
    assert train.tolist() == [0, 1, 2, *range(13, 20)]


def test_without_labels_or_embargo_it_is_plain_kfold():
    tests = []
    for train, test in PurgedKFold(5).split(23):
        assert sorted([*train, *test]) == list(range(23))
        tests.extend(test)
    assert tests == list(range(23))


def test_purging_removes_the_leak():
    # The target is a 20-day sum of pure noise: nothing can be predicted. A nearest
    # neighbour in TIME looks clever with plain k-fold, only because labels overlap.
    noise = np.random.default_rng(0).normal(size=3000)
    y = np.convolve(noise, np.ones(20), mode="valid")

    def boundary_correlation(cv: PurgedKFold) -> float:
        guess, truth = [], []
        for train, test in cv.split(len(y)):
            row = test[0]
            guess.append(y[train[np.abs(train - row).argmin()]])
            truth.append(y[row])
        return np.corrcoef(guess, truth)[0, 1]

    assert boundary_correlation(PurgedKFold(100)) > 0.85  # theory: 19/20
    # Theory: 0, with a standard error of 1 / sqrt(100).
    assert abs(boundary_correlation(PurgedKFold(100, label_horizon=19))) < 0.35


def test_label_end_times_are_mapped_to_positions():
    index = pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-05", "2024-01-08"])
    ends = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-05", "2024-03-01"])
    # Jan 4 falls between two samples: the window contains the sample of Jan 3, not Jan 5.
    assert label_end_positions(pd.Series(ends, index=index)).tolist() == [1, 2, 2, 3]


@pytest.mark.parametrize("n_groups, k", [(6, 2), (6, 1), (7, 3), (5, 4)])
def test_combinatorial_counts_and_paths(n_groups, k):
    cv = CombinatorialPurgedCV(n_groups, k)
    splits = list(cv.split(70))
    assert len(splits) == cv.n_splits == comb(n_groups, k)
    assert cv.n_paths * n_groups == cv.n_splits * k

    paths = cv.backtest_paths()
    assert paths.shape == (cv.n_paths, n_groups)
    groups = np.array_split(np.arange(70), n_groups)
    for g in range(n_groups):
        # Each path uses a split that really held out group g, and never the same twice.
        assert all(np.isin(groups[g], splits[s][1]).all() for s in paths[:, g])
        assert len(set(paths[:, g])) == cv.n_paths


def test_six_groups_two_tests_is_the_book_example():
    cv = CombinatorialPurgedCV(6, 2)
    assert (cv.n_splits, cv.n_paths) == (15, 5)


def test_bad_inputs():
    with pytest.raises(ValueError):
        PurgedKFold(1)
    with pytest.raises(ValueError):
        PurgedKFold(5, embargo=-1)
    with pytest.raises(ValueError):
        CombinatorialPurgedCV(5, 5)
    with pytest.raises(ValueError):
        list(PurgedKFold(5).split(3))
    with pytest.raises(ValueError, match="before it starts"):
        label_end_positions(pd.Series([0, 0], index=[0, 1]))
    with pytest.raises(ValueError, match="not both"):
        list(PurgedKFold(2, label_horizon=1).split(4, pd.Series(range(4))))
