"""Walk-forward testing: tune on the past, evaluate on the future, repeat.

If we try many parameters on the whole history and keep the best one, the
result looks great but is overfitted: the parameters were chosen *knowing* the
future. Walk-forward testing imitates what a real trader can do:

    |---- train ----|-- test --|
              |---- train ----|-- test --|
                        |---- train ----|-- test --|

For each fold, every parameter set is backtested on the train window, the best
one (by Sharpe ratio by default) is kept, then it is run on the next, unseen
test window. Only the test windows are glued together into the out-of-sample
equity curve, which is the honest estimate of performance.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mini_quant import metrics
from mini_quant.backtest import BacktestConfig, Backtester
from mini_quant.strategies.base import Strategy


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame  # one row per fold: dates, chosen params, train and test scores
    returns: pd.Series  # out-of-sample daily returns, test windows glued together
    equity: pd.Series  # out-of-sample equity curve built from those returns


def param_combinations(grid: Mapping[str, Sequence]) -> list[dict]:
    """{"a": [1, 2], "b": [3]} -> [{"a": 1, "b": 3}, {"a": 2, "b": 3}]."""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def _score_of(returns: pd.Series, score: Callable[[pd.Series], float]) -> float:
    value = score(returns)
    # A NaN score (e.g. a strategy that never traded) can never be the best.
    return -np.inf if value is None or np.isnan(value) else float(value)


def walk_forward(
    prices: pd.DataFrame,
    make_strategy: Callable[..., Strategy],
    param_grid: Mapping[str, Sequence],
    train_size: int = 504,
    test_size: int = 126,
    config: BacktestConfig | None = None,
    score: Callable[[pd.Series], float] = metrics.sharpe_ratio,
    warmup: int = 0,
) -> WalkForwardResult:
    """Run a rolling walk-forward optimization.

    Args:
        prices: clean price frame (dates x tickers).
        make_strategy: builds a strategy from keyword parameters, e.g. the class
            ``MACrossover`` itself. Combinations it rejects with ValueError are skipped.
        param_grid: candidate values per parameter.
        train_size: number of days used to choose the parameters (504 = ~2 years).
        test_size: number of days traded with them afterwards (126 = ~6 months).
        config: costs and initial cash, shared by every backtest.
        score: function of daily returns to maximize (default: Sharpe ratio).
        warmup: days skipped before the first train window, so that slow indicators
            (e.g. a 200-day average) are ready when the first window starts.

    Each backtest receives all the prices *before* its window as warm-up history
    (indicators need it), but nothing after the window ends.
    """
    config = config or BacktestConfig()
    combos = param_combinations(param_grid)
    if not combos:
        raise ValueError("param_grid is empty")
    if len(prices) < warmup + train_size + test_size:
        raise ValueError("not enough data for a single train + test fold")

    def backtest(params: dict, start: int, end: int) -> pd.Series:
        # prices.iloc[:end] -> the strategy can never see data after the window.
        bt = Backtester(prices.iloc[:end], make_strategy(**params), config)
        return bt.run(start=prices.index[start]).returns

    rows, oos = [], []
    for train_start in range(warmup, len(prices) - train_size - test_size + 1, test_size):
        train_end = train_start + train_size
        test_end = min(train_end + test_size, len(prices))

        best_params, best_score = None, -np.inf
        for params in combos:
            try:
                s = _score_of(backtest(params, train_start, train_end), score)
            except ValueError:
                continue  # invalid combination, e.g. fast >= slow
            if best_params is None or s > best_score:
                best_params, best_score = params, s
        if best_params is None:
            raise ValueError("no valid parameter combination")

        # The test run starts on the last train day: it decides there and trades on the
        # first test day, so the returns cover exactly the test window.
        test_returns = backtest(best_params, train_end - 1, test_end)
        oos.append(test_returns)
        rows.append(
            {
                "train_start": prices.index[train_start],
                "train_end": prices.index[train_end - 1],
                "test_start": prices.index[train_end],
                "test_end": prices.index[test_end - 1],
                "params": best_params,
                "train_score": best_score,
                "test_score": score(test_returns),
            }
        )

    returns = pd.concat(oos)
    equity = config.initial_cash * (1.0 + returns).cumprod()
    return WalkForwardResult(folds=pd.DataFrame(rows), returns=returns, equity=equity)
