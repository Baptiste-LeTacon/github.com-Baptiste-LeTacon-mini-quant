"""Performance metrics.

Sharpe ratio, max drawdown, CAGR and turnover of a backtest.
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


def cagr(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate of an equity curve.

    The constant yearly return that would turn the first value into the last.

    Formula::

        years = (number of points - 1) / periods_per_year
        CAGR  = (equity_end / equity_start) ** (1 / years) - 1

    Example: 100 -> 121 over 2 years (505 daily points) gives 1.21 ** 0.5 - 1 = 10%.

    Args:
        equity: portfolio value over time, one point per bar.
        periods_per_year: 252 for daily bars, 52 for weekly, 12 for monthly.

    Returns:
        The annual growth rate as a fraction (0.10 = 10% per year), or NaN when
        there are fewer than two points (no time has passed).

    Raises:
        ValueError: if the equity curve has a value <= 0, where compounding
            is not defined.
    """
    e = pd.Series(equity, dtype=float).dropna()
    if len(e) < 2:
        return float("nan")
    if (e <= 0).any():
        raise ValueError("equity must be strictly positive to compute a CAGR")

    # n points span n - 1 periods (bars), e.g. 253 daily closes = 252 returns = 1 year.
    # We count bars, not calendar dates, to stay consistent with sharpe_ratio.
    years = (len(e) - 1) / periods_per_year

    # Only the start and the end matter: the path in between does not.
    total_growth = e.iloc[-1] / e.iloc[0]

    # Geometric (compounded) mean, not arithmetic: +50% then -50% is a loss.
    return float(total_growth ** (1.0 / years) - 1.0)


def turnover(positions: pd.DataFrame | pd.Series) -> float:
    """Average turnover per period of a weights frame (one column per asset).

    Turnover measures how much of the portfolio is traded each period.

    Formula::

        turnover_t = sum over assets i of |w_i,t - w_i,t-1|
        turnover   = mean over t of turnover_t

    Example: going from 100% in A to 100% in B sells 1.0 and buys 1.0, so the
    turnover of that day is 2.0 (200%).

    Args:
        positions: portfolio weights (fraction of equity in each asset), with
            dates as rows and assets as columns. A Series is a single asset.

    Returns:
        The average turnover per period, or NaN for an empty input.
    """
    w = pd.DataFrame(positions, dtype=float)
    if w.empty:
        return float("nan")

    # A missing weight means "no position in that asset".
    w = w.fillna(0.0)

    # Change in weight from one period to the next.
    changes = w.diff()

    # The portfolio starts in cash (all weights 0), so on the first day the change
    # is the first weights themselves. Buying the first positions costs fees too.
    changes.iloc[0] = w.iloc[0]

    # Absolute value: a sell costs as much as a buy. We sum buys and sells
    # (two-way turnover); some desks report half of this (one-way).
    per_period = changes.abs().sum(axis=1)
    return float(per_period.mean())
