"""Three ways to cross-validate the same model, and how much two of them lie.

- ``shuffled``: rows drawn at random, the default habit in machine learning. The day
  before and the day after a test day are in the training set, with almost the same features
  and almost the same target. A flexible model only has to remember them.
- ``contiguous``: blocks of consecutive dates. The leak remains at the edges of each block.
- ``purged``: blocks, minus the training samples whose target overlaps the test period, plus
  an embargo (Lopez de Prado 2018, chapter 7).

The score is the information coefficient (IC): the average, over dates, of the rank
correlation between predictions and outcomes. For monthly returns a true IC of 0.03 to 0.05
is already useful. An IC of 0.3 is a bug.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from mini_quant.ml.dataset import Panel
from mini_quant.ml.models import Model
from mini_quant.validation.cross_validation import PurgedKFold

CVMethod = Literal["shuffled", "contiguous", "purged"]


def rank_ic(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Spearman correlation of each row. Rows with constant predictions score 0."""
    p = pd.DataFrame(prediction).rank(axis=1).to_numpy()
    y = pd.DataFrame(target).rank(axis=1).to_numpy()
    p = p - p.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    norm = np.sqrt((p**2).sum(axis=1) * (y**2).sum(axis=1))
    return np.divide((p * y).sum(axis=1), norm, out=np.zeros(len(p)), where=norm > 1e-12)


def _splits(
    n_dates: int,
    n_assets: int,
    method: CVMethod,
    n_splits: int,
    horizon: int,
    embargo: int,
    seed: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Boolean masks (dates x assets) of the training and test samples of each fold."""
    shape = (n_dates, n_assets)
    if method == "shuffled":
        fold = np.random.default_rng(seed).permutation(n_dates * n_assets) % n_splits
        for k in range(n_splits):
            test = (fold == k).reshape(shape)
            yield ~test, test
        return
    if method not in ("contiguous", "purged"):
        raise ValueError(f"unknown method {method!r}")
    cv = PurgedKFold(n_splits, horizon, embargo) if method == "purged" else PurgedKFold(n_splits)
    for train_rows, test_rows in cv.split(n_dates):
        train, test = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
        train[train_rows], test[test_rows] = True, True
        yield train, test


def cross_validated_ic(
    panel: Panel,
    make_model: Callable[[], Model],
    method: CVMethod = "purged",
    n_splits: int = 5,
    embargo: int = 21,
    seed: int = 0,
) -> float:
    """Average IC of held-out predictions.

    Args:
        panel: result of ``make_panel``.
        make_model: builds a fresh, unfitted model.
        method: see the module docstring.
        n_splits: number of folds.
        embargo: extra dates dropped after each test block ("purged" only).
        seed: for the "shuffled" method.
    """
    rows = np.flatnonzero(panel.labelled)
    if len(rows) and len(rows) != rows[-1] - rows[0] + 1:
        # Purging counts rows, so a hole in the dates would make it purge too little.
        raise ValueError("labelled dates must be consecutive")
    x, y = panel.features[rows], panel.target[rows]
    prediction = np.full(y.shape, np.nan)
    for train, test in _splits(*y.shape, method, n_splits, panel.label_horizon, embargo, seed):
        if not train.any():
            raise ValueError("purging left no training sample: use fewer splits or more data")
        model = make_model()
        model.fit(x[train], y[train])
        prediction[test] = model.predict(x[test])
    return float(rank_ic(prediction, y).mean())


@dataclass(frozen=True)
class LeakageReport:
    """The same model scored three ways. Only the honest one is worth reading."""

    shuffled: float
    contiguous: float
    purged: float

    @property
    def illusion(self) -> float:
        """Part of the shuffled score that comes from the leak."""
        return self.shuffled - self.purged


def leakage_report(
    panel: Panel,
    make_model: Callable[[], Model],
    n_splits: int = 5,
    embargo: int = 21,
    seed: int = 0,
) -> LeakageReport:
    """Score one model with the three methods."""
    return LeakageReport(
        *(
            cross_validated_ic(panel, make_model, m, n_splits, embargo, seed)
            for m in ("shuffled", "contiguous", "purged")
        )
    )


def permutation_importance(
    panel: Panel, prediction_model: Model, rows: np.ndarray, seed: int = 0
) -> pd.Series:
    """Drop in IC when one feature is shuffled among the assets of each date (Breiman 2001).

    Args:
        panel: result of ``make_panel``.
        prediction_model: a fitted model.
        rows: date positions to evaluate on. Use dates the model was NOT trained on,
            otherwise features it merely memorised look important.

    Two features that say the same thing share the credit, so both can look useless.
    """
    x, y = panel.features[rows], panel.target[rows]
    n_dates, n_assets, n_features = x.shape
    rng = np.random.default_rng(seed)

    def score(values: np.ndarray) -> float:
        p = np.asarray(prediction_model.predict(values.reshape(-1, n_features)))
        return float(rank_ic(p.reshape(n_dates, n_assets), y).mean())

    base = score(x)
    drops = {}
    for j, name in enumerate(panel.names):
        shuffled = x.copy()
        shuffled[:, :, j] = rng.permuted(x[:, :, j], axis=1)
        drops[name] = base - score(shuffled)
    return pd.Series(drops).sort_values(ascending=False)
