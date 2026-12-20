"""Trend following: long when the fast moving average is above the slow one."""

from __future__ import annotations

import pandas as pd

from mini_quant.strategies.base import Strategy


class MACrossover(Strategy):
    def __init__(self, fast: int = 20, slow: int = 100):
        self.fast = fast
        self.slow = slow

    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        # TODO: compute rolling means and return +1 / 0 (or -1) per ticker
        raise NotImplementedError
