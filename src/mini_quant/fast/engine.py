"""Vectorised backtest engine for strategies known as a frame of target weights.

The event-driven ``Backtester`` calls a Python strategy every day, which is the
safest way to avoid look-ahead bias but too slow to test hundreds of variants.
Here the whole weights frame is computed beforehand, and only the accounting is
left: row t is decided at the close of day t and filled at the close of t+1,
with the same slippage, commission and position drift as the event loop.

One day of accounting, for asset j, with s = slippage and c = commission::

    V      = cash + sum_j shares_j * price_j            (equity before trading)
    x_j    = target_j * V - shares_j * price_j          (dollars to trade)
    fill_j = price_j * (1 + sign(x_j) * s)
    cost   = sum_j |x_j| * s  +  c * sum_j |x_j| * (1 + sign(x_j) * s)
    equity = V - cost

Since |x| * sign(x) = x, the cost needs only two sums, sum |x| and sum x::

    cost = (s + c) * sum_j |x_j| + s * c * sum_j x_j

A loop over days remains, because today's trade depends on yesterday's drifted
holdings *after costs*. But each step handles all strategies and assets at once,
so 500 strategies cost little more than one.

No look-ahead check is possible here: the engine cannot know how the weights
were computed. Row t must only use prices up to t.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from mini_quant.backtest import BPS, BacktestConfig, BacktestResult

Rebalance = Literal["daily", "on_change"]

# The event loop ignores trades below one millionth of equity (rounding noise).
DUST = 1e-6


@dataclass
class FastResult(BacktestResult):
    """A ``BacktestResult`` with daily totals instead of a list of trades.

    ``trades`` stays empty: building one row per fill is a large part of the event
    loop's run time. ``summary()`` returns the same keys and values regardless.
    """

    costs: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # in currency
    turnover: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # traded / equity
    n_trades: int = 0

    def summary(self, risk_free: float = 0.0) -> dict[str, float]:
        """Headline metrics, with the same definitions as ``BacktestResult.summary``."""
        out = super().summary(risk_free)
        out["n_trades"] = float(self.n_trades)
        out["costs"] = float(self.costs.sum())
        return out


@dataclass
class _Paths:
    """Raw output of the simulation: arrays of shape (days, strategies[, assets])."""

    equity: np.ndarray
    returns: np.ndarray
    costs: np.ndarray
    turnover: np.ndarray
    n_trades: np.ndarray
    bust_day: np.ndarray  # first day with equity <= 0, or n_days if it never happens
    positions: np.ndarray | None


def _check_prices(prices: pd.DataFrame) -> np.ndarray:
    if prices.empty:
        raise ValueError("prices must not be empty")
    if not (prices.index.is_monotonic_increasing and prices.index.is_unique):
        raise ValueError("prices must have a sorted index without duplicates")
    if not prices.columns.is_unique:
        raise ValueError("prices have duplicate columns")
    px = prices.to_numpy(dtype=float)
    if not np.isfinite(px).all():
        raise ValueError("prices contain NaN or infinite values; clean them first")
    if (px <= 0).any():
        raise ValueError("prices must be strictly positive")
    return px


def _align_weights(prices: pd.DataFrame, weights: pd.DataFrame) -> np.ndarray:
    """Weights as an array in the order of the price columns; missing means flat."""
    if not weights.index.equals(prices.index):
        raise ValueError("target weights must have the same index as prices")
    if not weights.columns.is_unique:
        raise ValueError("target weights have duplicate columns")
    unknown = weights.columns.difference(prices.columns)
    if len(unknown):
        raise ValueError(f"target weights for unknown assets: {list(unknown)}")
    if not weights.columns.equals(prices.columns):
        weights = weights.reindex(columns=prices.columns)
    w = weights.to_numpy(dtype=float)
    if np.isinf(w).any():
        raise ValueError("target weights must be finite")
    return np.where(np.isnan(w), 0.0, w)


def _simulate(
    px: np.ndarray,
    targets: np.ndarray,
    config: BacktestConfig,
    rebalance: Rebalance,
    keep_positions: bool = False,
) -> _Paths:
    """Run the accounting for ``targets`` of shape (days, strategies, assets).

    ``targets`` is modified in place when a strategy goes bankrupt.
    """
    if rebalance not in ("daily", "on_change"):
        raise ValueError("rebalance must be 'daily' or 'on_change'")
    n_days, n_strats, _ = targets.shape
    slip, comm = config.slippage_bps * BPS, config.commission_bps * BPS

    # Row t of `decides` says whether the target decided at t triggers a trade.
    decides = None
    if rebalance == "on_change":
        decides = np.ones((n_days, n_strats), dtype=bool)
        decides[1:] = (targets[1:] != targets[:-1]).any(axis=2)

    cash = np.full(n_strats, float(config.initial_cash))
    shares = np.zeros(targets.shape[1:])
    previous = cash.copy()

    equity = np.empty((n_days, n_strats))
    equity[0] = cash
    returns = np.zeros((n_days, n_strats))
    costs = np.zeros((n_days, n_strats))
    turnover = np.zeros((n_days, n_strats))
    n_trades = np.zeros(n_strats, dtype=int)
    bust_day = np.full(n_strats, n_days)
    positions = np.zeros(targets.shape) if keep_positions else None

    for i in range(1, n_days):
        price = px[i]
        before = cash + (shares * price).sum(axis=1)

        # 1) Fill yesterday's decision at today's close.
        delta = targets[i - 1] * before[:, None] / price - shares
        dollars = delta * price
        size = np.abs(dollars)
        trade = size >= DUST * np.maximum(before, 1.0)[:, None]
        if decides is not None:
            trade &= decides[i - 1][:, None]
        delta *= trade
        dollars *= trade
        size *= trade

        net, gross = dollars.sum(axis=1), size.sum(axis=1)
        cost = (slip + comm) * gross + slip * comm * net
        cash -= net + cost
        shares += delta

        # 2) Mark to market.
        after = before - cost
        equity[i] = after
        returns[i] = after / previous - 1.0
        costs[i] = cost
        n_trades += trade.sum(axis=1)

        bust = after <= 0
        if bust.any():
            # The event loop stops here. In a batch the other strategies go on, so
            # the bankrupt one is replaced by one unit of idle cash: returns of 0.
            newly = bust & (bust_day == n_days)
            bust_day[newly] = i
            targets[i:, bust] = 0.0
            shares[bust] = 0.0
            cash[bust] = 1.0
            after = np.where(bust, 1.0, after)

        turnover[i] = gross / after
        if positions is not None:
            positions[i] = shares * price / after[:, None]
        previous = after

    return _Paths(equity, returns, costs, turnover, n_trades, bust_day, positions)


def run_weights(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    config: BacktestConfig | None = None,
    rebalance: Rebalance = "daily",
) -> FastResult:
    """Backtest one frame of target weights.

    Args:
        prices: clean price frame (dates x tickers), sorted by date.
        target_weights: same index as ``prices``. Row t is decided at the close of t
            and filled at the close of t+1, so the last row is never traded. NaN and
            missing columns mean "no position". Negative weights are shorts.
        config: costs and initial cash.
        rebalance: "daily" trades back to the target every day, exactly like
            ``Backtester`` does. "on_change" trades only when the target row differs
            from the previous one and lets the weights drift in between, which is
            cheaper for strategies that decide once a month.

    Returns:
        A ``FastResult``. As in ``Backtester``, the curves stop on the day of a
        bankruptcy (equity <= 0).
    """
    px = _check_prices(prices)
    targets = _align_weights(prices, target_weights)[:, None, :]
    paths = _simulate(px, targets, config or BacktestConfig(), rebalance, keep_positions=True)

    end = min(int(paths.bust_day[0]) + 1, len(prices))
    index = prices.index[:end]
    return FastResult(
        equity=pd.Series(paths.equity[:end, 0], index=index, name="equity"),
        positions=pd.DataFrame(paths.positions[:end, 0], index=index, columns=prices.columns),
        costs=pd.Series(paths.costs[:end, 0], index=index, name="costs"),
        turnover=pd.Series(paths.turnover[:end, 0], index=index, name="turnover"),
        n_trades=int(paths.n_trades[0]),
    )


def run_many(
    prices: pd.DataFrame,
    weights: Mapping[str, pd.DataFrame] | Iterable[tuple],
    config: BacktestConfig | None = None,
    rebalance: Rebalance = "daily",
    batch_size: int = 128,
) -> pd.DataFrame:
    """Daily returns of many strategies on the same prices.

    Args:
        prices: clean price frame (dates x tickers), sorted by date.
        weights: ``{name: target weights}``, or an iterable of tuples whose first item
            is the name and last item the weights. A generator such as
            ``factors.iter_strategy_grid`` works: only ``batch_size`` frames are in
            memory at once.
        config: costs and initial cash.
        rebalance: see ``run_weights``.
        batch_size: strategies simulated together. Larger batches save little
            time beyond this and need more memory (150 MB for 4900 days x 30 assets).

    Returns:
        DataFrame of simple returns (dates from the second one x strategies). After a
        bankruptcy a strategy returns 0, so the frame has no holes.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    px = _check_prices(prices)
    config = config or BacktestConfig()
    items = iter(weights.items() if isinstance(weights, Mapping) else weights)

    names: list[str] = []
    blocks: list[np.ndarray] = []
    while batch := list(itertools.islice(items, batch_size)):
        names += [item[0] for item in batch]
        targets = np.stack([_align_weights(prices, item[-1]) for item in batch], axis=1)
        blocks.append(_simulate(px, targets, config, rebalance).returns[1:])
    if not names:
        raise ValueError("no strategy to run")
    if len(set(names)) != len(names):
        raise ValueError("strategy names must be unique")
    return pd.DataFrame(np.hstack(blocks), index=prices.index[1:], columns=names)
