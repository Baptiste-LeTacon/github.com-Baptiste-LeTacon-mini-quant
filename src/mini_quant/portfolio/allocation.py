"""From prices to a table of target weights, without look-ahead.

At the end of each month, estimate the risk from the last ``lookback`` returns, run one
of the optimisers, and keep these targets until the next month end. The result is meant
for a backtest engine; nothing is backtested here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import pandas as pd

from mini_quant.portfolio.covariance import (
    denoise_covariance,
    ewma_covariance,
    ledoit_wolf,
    sample_covariance,
)
from mini_quant.portfolio.hrp import hrp_weights
from mini_quant.portfolio.optimizers import (
    NoPositiveExcessReturnError,
    equal_risk_contribution,
    inverse_volatility,
    max_sharpe,
    min_variance,
)

Method = Literal[
    "equal_weight",
    "inverse_volatility",
    "min_variance",
    "max_sharpe",
    "risk_parity",
    "hrp",
]
CovarianceMethod = Literal["sample", "ewma", "ledoit_wolf", "denoised"]
Allocator = Callable[[pd.DataFrame], pd.Series]

COVARIANCES: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "sample": sample_covariance,
    "ewma": ewma_covariance,
    "ledoit_wolf": lambda returns: ledoit_wolf(returns).covariance,
    "denoised": lambda returns: denoise_covariance(returns).covariance,
}

# Offset aliases ("ME" = month end) and the calendar period each one closes.
PERIODS = {"D": "D", "W": "W", "ME": "M", "QE": "Q", "YE": "Y"}


def rebalance_dates(index: pd.DatetimeIndex, rebalance: str = "ME") -> pd.DatetimeIndex:
    """Last date actually present in ``index`` for each week, month, quarter or year.

    A calendar month end is often a weekend or a holiday, and has no price. Knowing that
    today is the last trading day of the month is not look-ahead: exchange calendars are
    published in advance. If the data stops in mid-month, its last date closes the group
    and therefore counts too: that single row may differ once more prices are added.
    """
    if rebalance not in PERIODS:
        raise ValueError(f"rebalance must be one of {sorted(PERIODS)}, got {rebalance!r}")
    # Periods have no time zone. Dropping it keeps the local calendar date.
    periods = index.tz_localize(None).to_period(PERIODS[rebalance])
    return index[~periods.duplicated(keep="last")]


def rebalance_weights(
    prices: pd.DataFrame,
    method: Method | Allocator = "risk_parity",
    lookback: int = 252,
    rebalance: str = "ME",
    covariance: CovarianceMethod = "ledoit_wolf",
    max_weight: float = 1.0,
) -> pd.DataFrame:
    """Daily target weights of a periodically rebalanced long-only portfolio.

    The row at date t uses prices up to and including the close of t. It is a decision
    taken at that close, so an engine must apply it to the return from t to t + 1, never
    to the return of t itself.

    Between two rebalancing dates the *target* is constant. An engine that trades back to
    target daily and one that lets positions drift will differ slightly.

    Args:
        prices: one column per asset, dates as a sorted DatetimeIndex.
        method: name of an optimiser, or a function that receives the window of returns
            (``lookback`` rows) and gives a Series of weights.
        lookback: number of returns in each window (needs ``lookback + 1`` prices).
        rebalance: "D", "W", "ME" (month end), "QE" or "YE".
        covariance: estimator used by the named methods.
        max_weight: cap per asset, for "min_variance" and "max_sharpe" only. A ValueError is
            raised if too few assets are usable at some date to be fully invested.

    Returns:
        A frame of the same shape as ``prices``. All zeros (cash) before the first
        rebalancing date with a full window. Afterwards rows sum to 1, except when:

        - no asset can be used: cash;
        - "max_sharpe" finds no portfolio with a positive mean return: cash.

        An asset with a missing or constant price in the window (not listed yet, for
        instance) gets 0 until the next rebalancing. Forward-fill isolated holes first.
    """
    _check_prices(prices)
    if lookback < 2:
        raise ValueError("lookback must be at least 2 returns")
    if not 0.0 < max_weight <= 1.0:
        raise ValueError("max_weight must be in (0, 1]")
    if max_weight < 1.0 and method not in ("min_variance", "max_sharpe"):
        raise ValueError("max_weight only applies to 'min_variance' and 'max_sharpe'")
    allocator = method if callable(method) else _named_allocator(method, covariance, max_weight)

    # fill_method=None: a missing price must stay missing, not become a 0% return.
    returns = prices.astype(float).pct_change(fill_method=None)
    targets = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    for date in rebalance_dates(prices.index, rebalance):
        end = prices.index.get_loc(date) + 1
        # Row 0 of returns is always missing, so a full window starts at row 1 or later.
        if end - lookback < 1:
            continue
        window = returns.iloc[end - lookback : end]
        # Work on usable assets only. max > min instead of std > 0: the std of a constant
        # is not exactly zero in floating point.
        usable = window.notna().all() & (window.max() > window.min())
        row = pd.Series(0.0, index=prices.columns)
        if usable.any():
            chosen = allocator(window.loc[:, usable])
            if not isinstance(chosen, pd.Series) or not chosen.index.isin(row.index).all():
                raise ValueError("method must return a Series of weights labelled by asset")
            if not np.isfinite(chosen.to_numpy(dtype=float)).all():
                raise ValueError(f"method returned missing weights on {date}")
            row[chosen.index] = chosen
        targets.loc[date] = row

    return targets.ffill().fillna(0.0)


def _named_allocator(method: str, covariance: str, max_weight: float) -> Allocator:
    if covariance not in COVARIANCES:
        raise ValueError(f"covariance must be one of {sorted(COVARIANCES)}, got {covariance!r}")
    estimate = COVARIANCES[covariance]
    bounds = (0.0, max_weight)

    def best_sharpe(returns: pd.DataFrame) -> pd.Series:
        try:
            return max_sharpe(returns.mean(), estimate(returns), bounds=bounds)
        except NoPositiveExcessReturnError:
            # Everything lost money: a long-only investor is better off in cash.
            return pd.Series(0.0, index=returns.columns)

    allocators: dict[str, Allocator] = {
        "equal_weight": lambda r: pd.Series(1.0 / r.shape[1], index=r.columns),
        "inverse_volatility": lambda r: inverse_volatility(estimate(r)),
        "min_variance": lambda r: min_variance(estimate(r), bounds=bounds),
        "max_sharpe": best_sharpe,
        "risk_parity": lambda r: equal_risk_contribution(estimate(r)),
        "hrp": lambda r: hrp_weights(estimate(r)),
    }
    if method not in allocators:
        raise ValueError(f"method must be one of {sorted(allocators)}, got {method!r}")
    return allocators[method]


def _check_prices(prices: pd.DataFrame) -> None:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty DataFrame")
    dates = prices.index
    if not (
        isinstance(dates, pd.DatetimeIndex) and dates.is_monotonic_increasing and dates.is_unique
    ):
        raise ValueError("prices need a DatetimeIndex with sorted and unique dates")
    if not prices.columns.is_unique:
        raise ValueError("asset names must be unique")
    if (prices <= 0).any(axis=None) or np.isinf(prices.to_numpy(dtype=float)).any():
        raise ValueError("prices must be finite and strictly positive")
