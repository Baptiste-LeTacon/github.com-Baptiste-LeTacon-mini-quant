"""Performance metrics.

Roadmap step 4: Sharpe, max drawdown, CAGR, turnover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe_ratio(
    returns: pd.Series,
    risk_free: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualized Sharpe ratio of periodic (by default daily) simple returns.

    Formula::

        excess_t = r_t - rf_per_period
        Sharpe   = mean(excess) / std(excess) * sqrt(periods_per_year)

    Args:
        returns: periodic simple returns, e.g. 0.01 for +1% on a day.
        risk_free: risk-free rate as an *annual* rate (0.04 means 4% per year),
            because that is how rates are quoted in practice.
        periods_per_year: 252 for daily bars, 52 for weekly, 12 for monthly.

    Returns:
        The annualized Sharpe ratio, or NaN when it is undefined (fewer than
        two returns, or returns with zero volatility).
    """
    # Missing values (e.g. the first day of pct_change()) carry no information.
    r = pd.Series(returns, dtype=float).dropna()

    # A standard deviation needs at least two points.
    if len(r) < 2:
        return float("nan")

    # Convert the annual risk-free rate to a per-period rate by compounding:
    # (1 + rf_period) ** periods_per_year == 1 + risk_free.
    rf_per_period = (1.0 + risk_free) ** (1.0 / periods_per_year) - 1.0
    excess = r - rf_per_period

    # ddof=1 gives the sample standard deviation, since we estimate the true
    # volatility from a sample of returns (this is also the pandas default).
    std = excess.std(ddof=1)

    # Constant returns have zero volatility: the ratio is not defined, so we
    # return NaN instead of +/- infinity. A small tolerance absorbs float noise.
    if std < 1e-12:
        return float("nan")

    # Mean scales with time (x N) and std with sqrt(time) (x sqrt(N)), so the
    # ratio scales with sqrt(N). This assumes returns are independent over time.
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough drop of an equity curve, as a negative fraction.

    Formula::

        running_peak_t = max(equity_0, ..., equity_t)
        drawdown_t     = equity_t / running_peak_t - 1
        max_drawdown   = min_t drawdown_t

    Example: equity [100, 120, 90, 130] peaks at 120 then falls to 90, so the
    max drawdown is 90 / 120 - 1 = -0.25 (a 25% loss from the peak).

    Args:
        equity: portfolio value over time (prices or account value, not returns).

    Returns:
        A number in [-1, 0]. 0.0 means the curve never fell below a prior peak.
        NaN for an empty series.

    Raises:
        ValueError: if the equity curve has a value <= 0, where a percentage
            drop from the peak is not meaningful.
    """
    e = pd.Series(equity, dtype=float).dropna()
    if e.empty:
        return float("nan")
    if (e <= 0).any():
        raise ValueError("equity must be strictly positive to compute a drawdown")

    # cummax() gives, at each date, the highest value seen so far.
    running_peak = e.cummax()
    drawdown = e / running_peak - 1.0  # always <= 0
    return float(drawdown.min())


def cagr(equity: pd.Series) -> float:
    """Compound annual growth rate of an equity curve. TODO"""
    raise NotImplementedError


def turnover(positions: pd.DataFrame) -> float:
    """Average daily turnover of a positions/weights frame. TODO"""
    raise NotImplementedError
