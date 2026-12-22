"""Walk-forward prediction: at each date, a model that could really have existed then.

    |------ train ------|gap|-- predict --|
    |---------- train ----------|gap|-- predict --|
    |-------------- train --------------|gap|-- predict --|

The gap is the part people forget. The target of day s is only known h days later, so on
day t the most recent usable sample is s = t - h. Training up to t - 1 would use
returns that have not happened yet.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini_quant.ml.dataset import Panel
from mini_quant.ml.models import Model


@dataclass(frozen=True)
class WalkForwardPrediction:
    signal: pd.DataFrame  # predicted rank, NaN before the first model exists
    refits: pd.DataFrame  # one row per model: first date used, last date used, samples
    models: list[Model]  # the fitted models, in the order of ``refits``


def walk_forward_predict(
    panel: Panel,
    make_model: Callable[[], Model],
    min_train: int = 756,
    refit_every: int = 126,
    sample_every: int = 5,
) -> WalkForwardPrediction:
    """Out-of-sample predictions for every date, from an expanding training window.

    Args:
        panel: result of ``make_panel``.
        make_model: builds a fresh, unfitted model.
        min_train: number of dates with a known target needed before the first model.
        refit_every: days between two trainings.
        sample_every: train on one date out of this many. Neighbouring dates have nearly the
            same features and target, so little is lost and training is that much faster.

    Returns:
        ``signal`` can be passed to ``factors.to_weights`` like any other signal: row t uses
        prices up to t only.
    """
    if min(min_train, refit_every, sample_every) < 1:
        raise ValueError("min_train, refit_every and sample_every must be at least 1")
    ready = np.flatnonzero(panel.ready)
    labelled = np.flatnonzero(panel.labelled)
    if len(labelled) <= min_train:
        raise ValueError("not enough dates with a known target for min_train")

    n_dates, n_assets, n_features = panel.features.shape
    # The target of row s is known at the close of row s + label_horizon.
    start = labelled[min_train - 1] + panel.label_horizon
    signal = np.full((n_dates, n_assets), np.nan)
    rows, models = [], []
    for refit in range(start, n_dates, refit_every):
        known = labelled[labelled + panel.label_horizon <= refit]
        # Count back from the latest one, so that the freshest sample is always used.
        train = known[::-1][::sample_every][::-1]
        model = make_model()
        model.fit(panel.features[train].reshape(-1, n_features), panel.target[train].ravel())

        test = ready[(ready >= refit) & (ready < refit + refit_every)]
        if len(test):
            x = panel.features[test].reshape(-1, n_features)
            signal[test] = np.asarray(model.predict(x)).reshape(len(test), n_assets)
        models.append(model)
        rows.append(
            {
                "refit": panel.dates[refit],
                "train_start": panel.dates[train[0]],
                "train_end": panel.dates[train[-1]],
                "n_samples": len(train) * n_assets,
            }
        )
    return WalkForwardPrediction(
        signal=pd.DataFrame(signal, index=panel.dates, columns=panel.assets),
        refits=pd.DataFrame(rows),
        models=models,
    )
