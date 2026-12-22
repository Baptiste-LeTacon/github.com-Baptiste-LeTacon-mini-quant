"""Turn prices into a supervised learning problem: features known at t, target after t.

Each sample is one asset on one date. We predict its *rank* among the other assets, not
its return: ranks have no outliers, and the direction of the whole market, which is much
harder to predict, disappears from the problem.

    features at t                       target of t
    prices up to t, ranked   ->   rank of P_{t+1+h} / P_{t+1} - 1
                                  known only at the close of t+1+h

That last line matters most. Two samples closer than h + 1 days share part of their target,
so a model tested next to its training dates has already seen some of the answers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini_quant.factors import cross_section as cs
from mini_quant.factors.analysis import forward_returns


@dataclass(frozen=True)
class Panel:
    """Features and targets as arrays, one row per date.

    Attributes:
        features: shape (dates, assets, features). NaN during warm-up.
        target: shape (dates, assets), centred ranks. NaN where the future is not known yet.
        label_horizon: rows after its own that each target uses (delay + horizon).
        names: feature names.
        dates, assets: labels of the first two axes.
    """

    features: np.ndarray
    target: np.ndarray
    label_horizon: int
    names: tuple[str, ...]
    dates: pd.DatetimeIndex
    assets: pd.Index

    @property
    def ready(self) -> np.ndarray:
        """Dates on which every feature of every asset is available."""
        return np.isfinite(self.features).all(axis=(1, 2))

    @property
    def labelled(self) -> np.ndarray:
        """Dates that can train or test a model: features and target both known."""
        return self.ready & np.isfinite(self.target).all(axis=1)


def _centred_rank(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank scaled to [-0.5, 0.5], with mean 0 on each date."""
    n = frame.notna().sum(axis=1)
    centred = frame.rank(axis=1).sub((n + 1) / 2, axis=0)
    return centred.div((n - 1).where(n > 1), axis=0)


def feature_frames(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The raw signals given to the models, before ranking.

    They are the signals of ``factors`` and nothing else. Inventing dozens of new features
    until one of them works would be one more hidden search.
    """
    return {
        "momentum_21": cs.momentum(prices, 21, 0),
        "momentum_63": cs.momentum(prices, 63, 0),
        "momentum_126": cs.momentum(prices, 126, 21),
        "momentum_252": cs.momentum(prices, 252, 21),
        "residual_momentum_126": cs.residual_momentum(prices, 126, 21),
        "residual_momentum_252": cs.residual_momentum(prices, 252, 21),
        "reversal_5": cs.short_term_reversal(prices, 5),
        "low_vol_21": cs.low_volatility(prices, 21),
        "low_vol_126": cs.low_volatility(prices, 126),
        "high_252": cs.high_52w(prices, 252),
        "skewness_126": cs.skewness(prices, 126),
    }


def make_panel(
    prices: pd.DataFrame,
    horizon: int = 21,
    delay: int = 1,
    features: dict[str, pd.DataFrame] | None = None,
) -> Panel:
    """Build the learning problem.

    Args:
        prices: clean price frame (dates x assets).
        horizon: days over which the target return is measured.
        delay: days between the decision and the trade, 1 like the backtester.
        features: raw signals, each shaped like ``prices``; default ``feature_frames``.
            Row t of each must use prices up to t only.
    """
    if prices.shape[1] < 3:
        raise ValueError("need at least 3 assets to rank them")
    frames = feature_frames(prices) if features is None else features
    if not frames:
        raise ValueError("need at least one feature")
    for name, frame in frames.items():
        if not (frame.index.equals(prices.index) and frame.columns.equals(prices.columns)):
            raise ValueError(f"feature {name!r} must have the same index and columns as prices")
    return Panel(
        features=np.stack(
            [_centred_rank(f).to_numpy(dtype=float) for f in frames.values()], axis=2
        ),
        target=_centred_rank(forward_returns(prices, horizon, delay)).to_numpy(dtype=float),
        label_horizon=horizon + delay,
        names=tuple(frames),
        dates=pd.DatetimeIndex(prices.index),
        assets=prices.columns,
    )
