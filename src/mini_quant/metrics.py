"""Performance metrics.

Roadmap step 4: Sharpe, max drawdown, CAGR, turnover.
"""

from __future__ import annotations

import pandas as pd

TRADING_DAYS = 252


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Annualized Sharpe ratio of daily returns. TODO"""
    raise NotImplementedError


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough drop of an equity curve, as a negative fraction. TODO"""
    raise NotImplementedError


def cagr(equity: pd.Series) -> float:
    """Compound annual growth rate of an equity curve. TODO"""
    raise NotImplementedError


def turnover(positions: pd.DataFrame) -> float:
    """Average daily turnover of a positions/weights frame. TODO"""
    raise NotImplementedError
