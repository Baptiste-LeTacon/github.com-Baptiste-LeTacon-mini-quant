"""Mean reversion: fade large deviations of price from its rolling mean (z-score)."""

from __future__ import annotations

import pandas as pd

from mini_quant.strategies.base import Strategy


class ZScoreMeanReversion(Strategy):
    def __init__(self, lookback: int = 20, entry_z: float = 2.0, exit_z: float = 0.5):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        # TODO: z = (price - rolling mean) / rolling std; short above entry_z, long below -entry_z
        raise NotImplementedError
