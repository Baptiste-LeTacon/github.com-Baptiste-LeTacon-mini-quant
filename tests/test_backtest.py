import numpy as np
import pandas as pd
import pytest

from mini_quant.backtest import BacktestConfig, Backtester
from mini_quant.strategies import Strategy


class Constant(Strategy):
    """Always hold the same weights."""

    def __init__(self, weights):
        self.weights = pd.Series(weights, dtype=float)

    def target_positions(self, history):
        return self.weights


class Spy(Strategy):
    """Records the last date it was allowed to see."""

    def __init__(self):
        self.seen = []

    def target_positions(self, history):
        self.seen.append(history.index[-1])
        return pd.Series({"A": 1.0})


NO_COSTS = BacktestConfig(initial_cash=1000.0, commission_bps=0.0, slippage_bps=0.0)


def test_cash_only_stays_flat(random_prices):
    res = Backtester(random_prices, Constant({}), NO_COSTS).run()
    assert np.allclose(res.equity, 1000.0)
    assert res.trades.empty


def test_buy_and_hold_tracks_price_from_next_day(random_prices):
    res = Backtester(random_prices[["A"]], Constant({"A": 1.0}), NO_COSTS).run()
    # Day 0: decide. Day 1: buy at the close. Afterwards equity moves with A.
    expected = 1000.0 * random_prices["A"] / random_prices["A"].iloc[1]
    assert res.equity.iloc[0] == pytest.approx(1000.0)
    assert np.allclose(res.equity.iloc[1:], expected.iloc[1:])
    assert len(res.trades) == 1


def test_strategy_never_sees_the_future(random_prices):
    spy = Spy()
    Backtester(random_prices, spy, NO_COSTS).run()
    # On each call, the newest visible date is strictly increasing: one day at a time,
    # and the last day is never used to decide (there is no "tomorrow" to trade).
    assert spy.seen == list(random_prices.index[:-1])


def test_costs_are_charged():
    prices = pd.DataFrame(
        {"A": [100.0, 100.0, 100.0]}, index=pd.bdate_range("2021-01-01", periods=3)
    )
    cfg = BacktestConfig(initial_cash=1000.0, commission_bps=10.0, slippage_bps=20.0)
    res = Backtester(prices, Constant({"A": 1.0}), cfg).run()
    trade = res.trades.iloc[0]
    assert trade["price"] == pytest.approx(100.0 * 1.002)  # bought 0.2% above the close
    assert trade["commission"] == pytest.approx(trade["notional"] * 0.001)
    # The price never moves, so the only loss is costs: 0.2% slippage + 0.1% commission.
    assert res.equity.iloc[-1] == pytest.approx(1000.0 * (1 - 0.002 - 0.001), rel=1e-3)


def test_short_position_profits_when_price_falls():
    prices = pd.DataFrame(
        {"A": [100.0, 100.0, 80.0]}, index=pd.bdate_range("2021-01-01", periods=3)
    )
    res = Backtester(prices, Constant({"A": -1.0}), NO_COSTS).run()
    assert res.equity.iloc[-1] == pytest.approx(1200.0)


def test_start_uses_earlier_rows_as_warmup(random_prices):
    start = random_prices.index[100]
    spy = Spy()
    res = Backtester(random_prices, spy, NO_COSTS).run(start=start)
    assert res.equity.index[0] == start
    assert spy.seen[0] == start


def test_summary_keys(random_prices):
    res = Backtester(random_prices, Constant({"A": 0.5, "B": 0.5})).run()
    s = res.summary()
    assert {"sharpe", "cagr", "max_drawdown", "turnover", "n_trades", "costs"} <= set(s)
    assert s["costs"] > 0


def test_rejects_nan_prices(random_prices):
    bad = random_prices.copy()
    bad.iloc[5, 0] = np.nan
    with pytest.raises(ValueError):
        Backtester(bad, Constant({}))
