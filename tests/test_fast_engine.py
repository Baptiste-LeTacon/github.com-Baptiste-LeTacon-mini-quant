"""The vectorised engine must agree with the event loop, and with pencil and paper."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mini_quant.backtest import BacktestConfig, Backtester
from mini_quant.fast import run_many, run_weights
from mini_quant.strategies import Strategy

FREE = BacktestConfig(commission_bps=0.0, slippage_bps=0.0)


class Replay(Strategy):
    """Feeds a precomputed weights frame to the event loop."""

    def __init__(self, weights):
        self.weights = weights

    def target_positions(self, history):
        return self.weights.iloc[len(history) - 1]


def make_prices(rng, n_days, n_assets, vol=0.02):
    steps = rng.normal(0.0, vol, size=(n_days, n_assets))
    index = pd.bdate_range("2020-01-01", periods=n_days)
    columns = [f"A{j}" for j in range(n_assets)]
    return pd.DataFrame(50 * np.exp(np.cumsum(steps, axis=0)), index=index, columns=columns)


def frame(values, prices):
    return pd.DataFrame(np.asarray(values, dtype=float), index=prices.index, columns=prices.columns)


def assert_same(fast, slow, tol=1e-10):
    assert fast.equity.index.equals(slow.equity.index)
    assert np.abs(fast.equity / slow.equity - 1).max() < tol
    np.testing.assert_allclose(fast.positions, slow.positions, atol=tol)
    np.testing.assert_allclose(fast.returns, slow.returns, atol=tol)
    a, b = fast.summary(), slow.summary()
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-7, atol=1e-9, err_msg=key)


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    n_assets=st.integers(1, 5),
    commission=st.sampled_from([0.0, 1.0, 30.0]),
    slippage=st.sampled_from([0.0, 1.0, 50.0]),
    long_only=st.booleans(),
)
def test_daily_mode_equals_event_loop(seed, n_assets, commission, slippage, long_only):
    rng = np.random.default_rng(seed)
    prices = make_prices(rng, 60, n_assets)
    w = rng.uniform(-1.5, 1.5, size=prices.shape) / n_assets
    w = np.abs(w) if long_only else w
    w[rng.random(60) < 0.3] = 0.0  # some days fully in cash
    held = rng.random(60) < 0.5  # and targets that stay the same for a while
    for t in range(1, 60):
        if held[t]:
            w[t] = w[t - 1]
    weights = frame(w, prices)
    config = BacktestConfig(10_000.0, commission, slippage)
    assert_same(
        run_weights(prices, weights, config), Backtester(prices, Replay(weights), config).run()
    )


def test_daily_mode_equals_event_loop_over_a_long_history():
    # Rounding errors must not build up over the years.
    rng = np.random.default_rng(1)
    prices = make_prices(rng, 1500, 8, vol=0.01)
    weights = frame(rng.normal(0, 0.15, prices.shape), prices)
    assert_same(run_weights(prices, weights), Backtester(prices, Replay(weights)).run())


def test_bankruptcy_stops_on_the_same_day_as_the_event_loop():
    index = pd.bdate_range("2020-01-01", periods=6)
    prices = pd.DataFrame({"A": [100.0, 100.0, 110.0, 180.0, 90.0, 50.0]}, index=index)
    weights = frame([[-2.0]] * 6, prices)
    slow = Backtester(prices, Replay(weights)).run()
    fast = run_weights(prices, weights)
    assert len(slow.equity) == 4  # short 200%, then +64% in one day
    assert fast.equity.index.equals(slow.equity.index)
    np.testing.assert_allclose(fast.equity, slow.equity, rtol=1e-10)
    np.testing.assert_allclose(fast.positions, slow.positions, atol=1e-10)

    # In a batch, the other strategies are not affected and the dead one stays at 0.
    alone = run_weights(prices, frame([[0.5]] * 6, prices)).returns
    many = run_many(prices, {"bust": weights, "ok": frame([[0.5]] * 6, prices)})
    np.testing.assert_allclose(many["ok"], alone, atol=1e-14)
    np.testing.assert_allclose(many["bust"].iloc[:3], slow.returns, atol=1e-12)
    assert (many["bust"].iloc[3:] == 0).all()
    assert (weights == -2.0).all().all()  # the caller's data is left alone


def test_cost_of_a_single_trade_by_hand():
    index = pd.bdate_range("2020-01-01", periods=3)
    prices = pd.DataFrame({"A": [80.0, 100.0, 100.0]}, index=index)
    config = BacktestConfig(100_000.0, commission_bps=10.0, slippage_bps=10.0)
    res = run_weights(prices, frame([[1.0]] * 3, prices), config, rebalance="on_change")
    # 1000 shares bought at 100.1: slippage 100, commission 100_100 * 0.001 = 100.1.
    assert res.costs.iloc[1] == pytest.approx(200.1)
    assert res.equity.iloc[-1] == pytest.approx(99_799.9)
    assert res.turnover.iloc[1] == pytest.approx(100_000 / 99_799.9)
    assert res.n_trades == 1


def test_on_change_is_buy_and_hold_when_the_target_is_constant():
    prices = make_prices(np.random.default_rng(2), 200, 2)
    res = run_weights(prices, frame([[0.5, -0.3]] * 200, prices), FREE, rebalance="on_change")
    growth = prices / prices.iloc[1]
    expected = 100_000 * (1 + 0.5 * (growth["A0"] - 1) - 0.3 * (growth["A1"] - 1))
    np.testing.assert_allclose(res.equity.iloc[1:], expected.iloc[1:], rtol=1e-12)
    assert res.n_trades == 2


def test_on_change_trades_once_per_new_target():
    prices = make_prices(np.random.default_rng(3), 90, 2)
    w = np.repeat([[0.5, 0.5], [0.2, -0.8], [0.0, 1.0]], 30, axis=0)
    res = run_weights(prices, frame(w, prices), FREE, rebalance="on_change")
    # Decided on rows 0, 30 and 60, hence filled on rows 1, 31 and 61.
    assert list(np.flatnonzero(res.turnover)) == [1, 31, 61]
    equity = 100_000.0
    for start, end, target in [(1, 31, w[0]), (31, 61, w[30]), (61, 89, w[60])]:
        equity *= 1 + target @ (prices.iloc[end] / prices.iloc[start] - 1).to_numpy()
    assert res.equity.iloc[-1] == pytest.approx(equity, rel=1e-12)


def test_on_change_equals_daily_when_the_target_always_changes():
    rng = np.random.default_rng(4)
    prices = make_prices(rng, 100, 3)
    weights = frame(rng.normal(0, 0.3, prices.shape), prices)
    a = run_weights(prices, weights, rebalance="daily")
    b = run_weights(prices, weights, rebalance="on_change")
    np.testing.assert_allclose(a.equity, b.equity, rtol=1e-14)


@pytest.mark.parametrize("rebalance", ["daily", "on_change"])
@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_run_many_equals_one_by_one(rebalance, batch_size):
    rng = np.random.default_rng(5)
    prices = make_prices(rng, 80, 4)
    weights = {f"s{k}": frame(rng.normal(0, 0.3, prices.shape).round(0), prices) for k in range(7)}
    many = run_many(prices, weights, rebalance=rebalance, batch_size=batch_size)
    assert list(many.columns) == list(weights)
    for name, w in weights.items():
        single = run_weights(prices, w, rebalance=rebalance).returns
        assert many.index.equals(single.index)
        np.testing.assert_allclose(many[name], single, atol=1e-13)
    lazily = run_many(prices, ((n, "meta", w) for n, w in weights.items()), rebalance=rebalance)
    np.testing.assert_allclose(lazily, many, atol=1e-14)


def test_decision_at_t_has_no_effect_before_the_fill_plus_one():
    rng = np.random.default_rng(6)
    prices = make_prices(rng, 50, 3)
    w = rng.normal(0, 0.3, prices.shape)
    changed = w.copy()
    changed[20:] += 1.0
    a = run_weights(prices, frame(w, prices), FREE).equity
    b = run_weights(prices, frame(changed, prices), FREE).equity
    # Decided at 20, filled at 21, so the first profit or loss comes on day 22.
    assert (a.iloc[:22] == b.iloc[:22]).all()
    assert a.iloc[22] != b.iloc[22]


def test_missing_weights_mean_flat():
    prices = make_prices(np.random.default_rng(7), 20, 2)
    partial = pd.DataFrame({"A1": np.where(np.arange(20) < 5, np.nan, 0.5)}, index=prices.index)
    full = pd.DataFrame({"A0": 0.0, "A1": partial["A1"].fillna(0.0)}, index=prices.index)
    np.testing.assert_array_equal(
        run_weights(prices, partial).equity, run_weights(prices, full).equity
    )


def test_bad_input_is_rejected():
    prices = make_prices(np.random.default_rng(8), 10, 2)
    w = frame(np.zeros(prices.shape), prices)
    for bad_prices in (prices.iloc[:0], prices.where(prices > prices.max().max() - 1), -prices):
        with pytest.raises(ValueError):
            run_weights(bad_prices, w)
    with pytest.raises(ValueError, match="same index"):
        run_weights(prices, w.iloc[1:])
    with pytest.raises(ValueError, match="unknown"):
        run_weights(prices, w.assign(Z=1.0))
    with pytest.raises(ValueError, match="finite"):
        run_weights(prices, w + np.inf)
    with pytest.raises(ValueError, match="rebalance"):
        run_weights(prices, w, rebalance="weekly")
    with pytest.raises(ValueError, match="no strategy"):
        run_many(prices, {})
    with pytest.raises(ValueError, match="unique"):
        run_many(prices, [("a", w), ("a", w)])
