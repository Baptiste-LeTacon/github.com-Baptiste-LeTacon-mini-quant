"""Trend following: long when the fast moving average is above the slow one.

Idea: prices that have been rising tend to keep rising for a while (momentum).
A fast moving average (e.g. 20 days) reacts quickly to the recent trend, a slow
one (e.g. 100 days) shows the long-term trend. When fast > slow, the recent
trend is up, so we buy; otherwise we stay in cash (or go short).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mini_quant.strategies.base import Strategy


class MACrossover(Strategy):
    def __init__(self, fast: int = 20, slow: int = 100, allow_short: bool = False):
        if not 0 < fast < slow:
            raise ValueError("need 0 < fast < slow")
        self.fast = fast
        self.slow = slow
        self.allow_short = allow_short

    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        n_assets = history.shape[1]
        # Not enough history for the slow average yet: stay flat.
        if len(history) < self.slow:
            return pd.Series(0.0, index=history.columns)

        # Only the last `slow` rows matter, which keeps the daily loop fast.
        window = history.iloc[-self.slow :]
        fast_ma = window.iloc[-self.fast :].mean()
        slow_ma = window.mean()

        down = -1.0 if self.allow_short else 0.0
        signal = pd.Series(np.where(fast_ma > slow_ma, 1.0, down), index=history.columns)
        # Equal weight across assets so the total exposure stays at most 100%.
        return signal / n_assets
