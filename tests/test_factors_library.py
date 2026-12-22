import numpy as np
import pandas as pd
import pytest

from mini_quant.factors import (
    WARMUP_DAYS,
    build_strategy_grid,
    grid_metadata,
    iter_strategy_grid,
    strategy_specs,
)
from mini_quant.fast import run_many

CUT = 350


def make_prices(n_days=420, n_assets=8):
    rng = np.random.default_rng(0)
    steps = rng.standard_normal((n_days, n_assets)) * np.linspace(0.004, 0.02, n_assets)
    index = pd.bdate_range("2015-01-01", periods=n_days)
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=index)


@pytest.fixture(scope="module")
def prices():
    return make_prices()


@pytest.fixture(scope="module")
def grid(prices):
    return build_strategy_grid(prices)


def test_grid_size_names_and_metadata(grid):
    meta = grid_metadata()
    assert 200 <= len(grid) <= 500
    assert meta.index.is_unique
    assert list(meta.index) == list(grid)
    assert meta["family"].nunique() == 9


def test_no_look_ahead_in_any_strategy(prices, grid):
    # A completely different future must leave every past decision untouched.
    rng = np.random.default_rng(1)
    other = prices.copy()
    shape = other.iloc[CUT + 1 :].shape
    other.iloc[CUT + 1 :] *= np.exp(np.cumsum(rng.normal(0, 0.05, shape), axis=0))
    unchanged_later = []
    for name, _, weights in iter_strategy_grid(other):
        past, before = weights.iloc[: CUT + 1], grid[name].iloc[: CUT + 1]
        np.testing.assert_allclose(past, before, atol=1e-10, err_msg=name)
        if np.allclose(weights.iloc[CUT + 1 :], grid[name].iloc[CUT + 1 :]):
            unchanged_later.append(name)
    # The test has teeth only if the new future does change later decisions.
    assert unchanged_later == []


def test_truncated_history_gives_the_same_weights(prices, grid):
    # Same idea with no future at all: catches code that uses the sample length.
    for name, _, weights in iter_strategy_grid(prices.iloc[: CUT + 1]):
        np.testing.assert_allclose(weights, grid[name].iloc[: CUT + 1], atol=1e-10, err_msg=name)


def test_exposure_of_every_strategy(grid):
    for spec in strategy_specs():
        w = grid[spec.name].to_numpy()
        gross = np.abs(w).sum(axis=1)
        assert np.isfinite(w).all()
        assert gross.max() <= (2.0 if spec.vol_target else 1.0) + 1e-9, spec.name
        if not spec.long_short:
            assert w.min() >= 0, spec.name
        elif spec.scheme in ("rank", "quantile", "zscore"):
            np.testing.assert_allclose(w.sum(axis=1), 0, atol=1e-10, err_msg=spec.name)
        if spec.monthly:
            changes = (np.diff(w, axis=0) != 0).any(axis=1).sum()
            assert changes <= 20, spec.name  # 420 business days are 20 months
        if spec.scheme in ("rank", "quantile", "zscore"):
            assert (gross[WARMUP_DAYS:] > 0).all(), spec.name


def test_grid_feeds_run_many_with_distinct_trials():
    # Equal volatilities: rankings are pure noise, so different lookbacks must disagree.
    # (With constant, well separated volatilities, all low_vol variants rightly coincide.)
    rng = np.random.default_rng(2)
    index = pd.bdate_range("2015-01-01", periods=1000)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (1000, 12)), 0)), index=index)
    returns = run_many(prices, iter_strategy_grid(prices))
    assert list(returns.columns) == [s.name for s in strategy_specs()]
    assert returns.notna().all().all()
    assert not returns.iloc[WARMUP_DAYS:].T.round(12).duplicated().any()
