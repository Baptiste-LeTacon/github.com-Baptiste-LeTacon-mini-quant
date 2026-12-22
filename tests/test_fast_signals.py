"""Vectorised signals must equal what the event-driven classes return day by day."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mini_quant.backtest import Backtester
from mini_quant.fast import ma_crossover_weights, run_weights, zscore_weights
from mini_quant.strategies import MACrossover, ZScoreMeanReversion


def day_by_day(prices, strategy):
    rows = [strategy.target_positions(prices.iloc[: t + 1]) for t in range(len(prices))]
    return pd.DataFrame(rows, index=prices.index)


def random_walk(seed, n_days=90, n_assets=3):
    steps = np.random.default_rng(seed).normal(0, 0.02, size=(n_days, n_assets))
    return pd.DataFrame(
        100 * np.exp(np.cumsum(steps, axis=0)), index=pd.bdate_range("2021-01-01", periods=n_days)
    )


def tie_prone(seed, n_days=70):
    """Small integers (equal averages are frequent) and prices that do not move."""
    rng = np.random.default_rng(seed)
    data = {
        "ints": rng.integers(1, 4, n_days).astype(float),
        "tenths": rng.integers(1, 4, n_days) / 10,
        "constant": np.full(n_days, 0.1),
        "frozen": np.where(np.arange(n_days) < 30, rng.uniform(5, 6, n_days), 5.3),
    }
    return pd.DataFrame(data, index=pd.bdate_range("2021-01-01", periods=n_days))


@settings(max_examples=12, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    fast=st.integers(1, 8),
    extra=st.integers(1, 15),
    short=st.booleans(),
    ties=st.booleans(),
)
def test_ma_crossover_matches_the_strategy(seed, fast, extra, short, ties):
    prices = tie_prone(seed) if ties else random_walk(seed)
    expected = day_by_day(prices, MACrossover(fast, fast + extra, short))
    actual = ma_crossover_weights(prices, fast, fast + extra, short)
    np.testing.assert_array_equal(actual, expected)


@settings(max_examples=12, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    lookback=st.integers(2, 20),
    entry=st.sampled_from([0.5, 1.0, 1.5, 2.0]),
    exit_z=st.sampled_from([0.0, 0.3]),
    ties=st.booleans(),
)
def test_zscore_matches_the_strategy(seed, lookback, entry, exit_z, ties):
    prices = tie_prone(seed) if ties else random_walk(seed)
    expected = day_by_day(prices, ZScoreMeanReversion(lookback, entry, exit_z))
    actual = zscore_weights(prices, lookback, entry, exit_z)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("strategy", "weights"),
    [
        (MACrossover(10, 50, True), lambda p: ma_crossover_weights(p, 10, 50, True)),
        (ZScoreMeanReversion(20, 1.5, 0.5), lambda p: zscore_weights(p, 20, 1.5, 0.5)),
    ],
)
def test_whole_backtest_matches_the_event_loop(strategy, weights):
    prices = random_walk(11, n_days=400)
    slow = Backtester(prices, strategy).run()
    fast = run_weights(prices, weights(prices))
    assert slow.trades.shape[0] > 100
    assert np.abs(fast.equity / slow.equity - 1).max() < 1e-10


def test_short_history_stays_flat_and_bad_parameters_fail():
    prices = random_walk(0, n_days=10)
    assert (ma_crossover_weights(prices, 5, 20) == 0).all().all()
    assert (zscore_weights(prices, 20) == 0).all().all()
    with pytest.raises(ValueError):
        ma_crossover_weights(prices, 20, 10)
    with pytest.raises(ValueError):
        zscore_weights(prices, 20, 1.0, 2.0)
    with pytest.raises(ValueError):
        ma_crossover_weights(prices.where(prices > 100), 2, 5)
