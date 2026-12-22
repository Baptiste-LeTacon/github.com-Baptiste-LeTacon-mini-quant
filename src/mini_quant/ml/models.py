"""Two models at the opposite ends of flexibility.

- Ridge regression draws a straight line and shrinks it: it can only weigh the signals.
- Gradient boosting adds up small decision trees: it can also find thresholds and
  interactions ("momentum works, but only for calm assets"), and memorise noise.

Financial data has very little signal, so the simple one is often hard to beat. Any object
with ``fit(X, y)`` and ``predict(X)`` can be used instead.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Model(Protocol):
    def fit(self, x: np.ndarray, y: np.ndarray) -> object: ...

    def predict(self, x: np.ndarray) -> np.ndarray: ...


class RidgeRegression:
    """Linear regression with an L2 penalty (Hoerl & Kennard 1970).

    Formula, on centred data with n samples::

        beta = (X'X / n + penalty * I)^-1  X'y / n

    The penalty is per sample, so its meaning does not change as the training window grows.
    It is needed because our signals overlap a lot (momentum over 6 and 12 months): plain
    least squares would give one a large positive weight and the other a large negative one.

    Features must share the same scale, which ranked features do.
    """

    def __init__(self, penalty: float = 0.01) -> None:
        if not penalty >= 0:
            raise ValueError("penalty must be >= 0")
        self.penalty = penalty
        self.coef_: np.ndarray | None = None
        self.intercept_ = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> RidgeRegression:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
            raise ValueError("need X of shape (samples, features) and one y per sample")
        mean_x, mean_y = x.mean(axis=0), y.mean()
        xc = x - mean_x
        gram = xc.T @ xc / len(x) + self.penalty * np.eye(x.shape[1])
        self.coef_ = np.linalg.solve(gram, xc.T @ (y - mean_y) / len(x))
        self.intercept_ = float(mean_y - mean_x @ self.coef_)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("call fit before predict")
        return np.asarray(x, dtype=float) @ self.coef_ + self.intercept_


def gradient_boosting(seed: int = 0, **overrides: object) -> Model:
    """Gradient boosted trees (Friedman 2001), the scikit-learn histogram version.

    The defaults are deliberately timid: shallow trees, a small learning rate and at least
    200 samples per leaf. With a signal this weak, a bigger model mostly learns noise.
    Early stopping is off because it would hold out *random* samples, the very leak that
    this package warns about.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    settings: dict[str, object] = {
        "max_iter": 150,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_samples_leaf": 200,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": seed,
    }
    return HistGradientBoostingRegressor(**(settings | overrides))
