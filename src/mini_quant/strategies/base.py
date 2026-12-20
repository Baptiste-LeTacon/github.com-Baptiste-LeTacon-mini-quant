from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """A strategy maps the price history known at time t to target positions."""

    @abstractmethod
    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        """Return target weights per ticker, using only rows of `history` (no future data)."""
