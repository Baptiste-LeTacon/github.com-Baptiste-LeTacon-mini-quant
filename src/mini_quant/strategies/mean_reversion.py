"""Mean reversion: fade large deviations of price from its rolling mean (z-score).

Idea: over short horizons, some prices overshoot and then come back to their
average. We measure how unusual today's price is with a z-score:

    z = (price - rolling mean) / rolling standard deviation

z = 2 means "two standard deviations above the recent average". We bet on a
return to the mean: short when z > entry_z, long when z < -entry_z, and close
the trade once |z| < exit_z. Using exit_z < entry_z (hysteresis) stops the
strategy from flipping in and out every day around the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mini_quant.strategies.base import Strategy


def zscore_step(state: np.ndarray, z: np.ndarray, entry_z: float, exit_z: float) -> np.ndarray:
    """Update positions (-1, 0, +1) from today's z-scores, with entry/exit thresholds."""
    new = state.copy()
    new[(state == 0) & (z > entry_z)] = -1.0  # far above the mean: short
    new[(state == 0) & (z < -entry_z)] = 1.0  # far below the mean: long
    new[(state == -1) & (z < exit_z)] = 0.0  # short has come back: close
    new[(state == 1) & (z > -exit_z)] = 0.0  # long has come back: close
    # A missing z (e.g. zero volatility) closes the trade.
    new[np.isnan(z)] = 0.0
    return new


class ZScoreMeanReversion(Strategy):
    def __init__(self, lookback: int = 20, entry_z: float = 2.0, exit_z: float = 0.5):
        if lookback < 2:
            raise ValueError("lookback must be at least 2")
        if not 0 <= exit_z < entry_z:
            raise ValueError("need 0 <= exit_z < entry_z")
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.reset()

    def reset(self) -> None:
        # The position depends on yesterday's position (are we already in a trade?),
        # so the strategy keeps state between calls.
        self._state: np.ndarray | None = None

    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        n_assets = history.shape[1]
        if self._state is None:
            self._state = np.zeros(n_assets)
        if len(history) < self.lookback:
            return pd.Series(0.0, index=history.columns)

        window = history.iloc[-self.lookback :]
        std = window.std(ddof=1).replace(0.0, np.nan)
        z = ((window.iloc[-1] - window.mean()) / std).to_numpy(dtype=float)

        self._state = zscore_step(self._state, z, self.entry_z, self.exit_z)
        return pd.Series(self._state / n_assets, index=history.columns)
