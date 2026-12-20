"""Pairs trading: trade the spread of two cointegrated assets."""

from __future__ import annotations

import pandas as pd

from mini_quant.strategies.base import Strategy


class PairsTrading(Strategy):
    def __init__(self, y: str, x: str, lookback: int = 60, entry_z: float = 2.0):
        self.y = y
        self.x = x
        self.lookback = lookback
        self.entry_z = entry_z

    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        # TODO: estimate hedge ratio (OLS), test cointegration (statsmodels coint),
        # trade the z-score of the spread
        raise NotImplementedError
