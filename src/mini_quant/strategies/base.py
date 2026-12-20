from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """A strategy maps the price history known at time t to target positions.

    The backtester calls ``target_positions`` once per day, in date order, with the
    prices up to and including that day. The answer is a Series of target weights
    per ticker: 0.5 means "50% of equity long", -0.5 means "50% of equity short".
    """

    @abstractmethod
    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        """Return target weights per ticker, using only rows of `history` (no future data)."""

    def reset(self) -> None:
        """Forget any internal state. Called by the backtester before each run."""
