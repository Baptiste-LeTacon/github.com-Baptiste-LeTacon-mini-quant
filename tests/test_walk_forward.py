import numpy as np
import pandas as pd
import pytest

from mini_quant.strategies import MACrossover, Strategy
from mini_quant.walk_forward import param_combinations, walk_forward


def test_param_combinations():
    combos = param_combinations({"a": [1, 2], "b": [3]})
    assert combos == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]


class Recorder(Strategy):
    """Holds k/2 of equity in A."""

    def __init__(self, k):
        self.k = k

    def target_positions(self, history):
        return pd.Series({"A": self.k / 2})


@pytest.fixture
def long_prices():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2015-01-01", periods=700)
    rets = rng.normal(0.0004, 0.01, size=(len(idx), 2))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=["A", "B"])


def test_folds_are_contiguous_and_out_of_sample(long_prices):
    res = walk_forward(long_prices, Recorder, {"k": [1, 2]}, train_size=200, test_size=100)
    folds = res.folds
    assert len(folds) == 5  # (700 - 200) / 100
    # Each test window starts right after its train window ...
    assert (folds["test_start"] > folds["train_end"]).all()
    # ... and the out-of-sample returns cover the test windows exactly, with no overlap.
    assert res.returns.index.is_unique
    assert res.returns.index[0] == folds["test_start"].iloc[0]
    assert res.returns.index[-1] == folds["test_end"].iloc[-1]
    assert len(res.equity) == len(res.returns)


def test_invalid_combinations_are_skipped(long_prices):
    grid = {"fast": [10, 300], "slow": [50]}  # fast=300 >= slow is invalid
    res = walk_forward(long_prices, MACrossover, grid, train_size=300, test_size=200)
    assert all(p["fast"] == 10 for p in res.folds["params"])


def test_best_params_chosen_by_score():
    # A steadily rising price: holding more of it (k=2) earns more.
    idx = pd.bdate_range("2015-01-01", periods=400)
    prices = pd.DataFrame({"A": 100 * 1.001 ** np.arange(400)}, index=idx)
    total_return = lambda r: float((1 + r).prod() - 1)
    res = walk_forward(
        prices, Recorder, {"k": [1, 2]}, train_size=200, test_size=100, score=total_return
    )
    assert all(p == {"k": 2} for p in res.folds["params"])
    assert (res.folds["test_score"] > 0).all()


def test_too_little_data(long_prices):
    with pytest.raises(ValueError):
        walk_forward(long_prices.iloc[:100], Recorder, {"k": [1]}, train_size=80, test_size=40)


def test_warmup_delays_first_fold(long_prices):
    res = walk_forward(long_prices, Recorder, {"k": [1]}, train_size=200, test_size=100, warmup=50)
    assert res.folds["train_start"].iloc[0] == long_prices.index[50]
