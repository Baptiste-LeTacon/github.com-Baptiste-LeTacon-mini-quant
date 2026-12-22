import numpy as np
import pandas as pd
import pytest

from mini_quant.backtest import BacktestConfig, Backtester
from mini_quant.strategies import MACrossover, PairsTrading, ZScoreMeanReversion
from mini_quant.strategies.mean_reversion import zscore_step

IDX = pd.bdate_range("2020-01-01", periods=400)


def frame(**cols):
    return pd.DataFrame(
        {k: np.asarray(v, dtype=float) for k, v in cols.items()},
        index=IDX[: len(next(iter(cols.values())))],
    )


# --- Moving-average crossover -------------------------------------------------


def test_ma_flat_during_warmup():
    s = MACrossover(fast=5, slow=20)
    w = s.target_positions(frame(A=np.linspace(100, 110, 10)))
    assert (w == 0).all()


def test_ma_long_in_uptrend_flat_or_short_in_downtrend():
    up = frame(A=np.linspace(100, 150, 50), B=np.linspace(150, 100, 50))
    w = MACrossover(fast=5, slow=20).target_positions(up)
    assert w["A"] == pytest.approx(0.5)  # equal weight over two assets
    assert w["B"] == 0.0
    w_short = MACrossover(fast=5, slow=20, allow_short=True).target_positions(up)
    assert w_short["B"] == pytest.approx(-0.5)


def test_ma_rejects_bad_windows():
    with pytest.raises(ValueError):
        MACrossover(fast=50, slow=20)


# --- Z-score mean reversion ---------------------------------------------------


def test_zscore_step_entry_and_exit():
    s = np.zeros(1)
    s = zscore_step(s, np.array([2.5]), 2.0, 0.5)
    assert s[0] == -1  # far above the mean: short
    s = zscore_step(s, np.array([1.0]), 2.0, 0.5)
    assert s[0] == -1  # still above exit level: keep the trade (hysteresis)
    s = zscore_step(s, np.array([0.2]), 2.0, 0.5)
    assert s[0] == 0  # back near the mean: close
    s = zscore_step(s, np.array([-3.0]), 2.0, 0.5)
    assert s[0] == 1  # far below: long


def test_mean_reversion_buys_after_a_drop():
    prices = np.full(30, 100.0) + np.tile([0.5, -0.5], 15)
    prices[-1] = 90.0  # sudden drop
    w = ZScoreMeanReversion(lookback=20).target_positions(frame(A=prices))
    assert w["A"] == 1.0


def test_mean_reversion_reset_clears_state():
    s = ZScoreMeanReversion(lookback=20)
    prices = np.full(30, 100.0) + np.tile([0.5, -0.5], 15)
    prices[-1] = 90.0
    s.target_positions(frame(A=prices))
    s.reset()
    assert s._state is None


# --- Pairs trading ------------------------------------------------------------


def cointegrated_pair(n=400, beta=1.5, seed=1):
    """x is a random walk; y = beta * x + a stationary (mean-reverting) spread."""
    rng = np.random.default_rng(seed)
    log_x = np.log(50) + np.cumsum(rng.normal(0, 0.01, n))
    spread = np.zeros(n)
    for t in range(1, n):  # AR(1) process: pulled back towards 0 each day
        spread[t] = 0.8 * spread[t - 1] + rng.normal(0, 0.01)
    log_y = 0.2 + beta * log_x + spread
    return frame(Y=np.exp(log_y), X=np.exp(log_x))


def test_pairs_estimates_hedge_ratio_and_detects_cointegration():
    prices = cointegrated_pair()
    s = PairsTrading("Y", "X", formation=252)
    s.target_positions(prices)
    assert s.beta == pytest.approx(1.5, abs=0.1)
    assert s.pvalue < 0.05


def test_pairs_ignores_independent_random_walks():
    rng = np.random.default_rng(3)
    prices = frame(
        Y=100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))),
        X=100 * np.exp(np.cumsum(rng.normal(0, 0.01, 400))),
    )
    s = PairsTrading("Y", "X", formation=252)
    w = s.target_positions(prices)
    assert s.pvalue > 0.05
    assert (w == 0).all()


def test_pairs_positions_are_market_neutral():
    prices = cointegrated_pair()
    s = PairsTrading("Y", "X", formation=252, entry_z=1.0, exit_z=0.2)
    res = Backtester(prices, s, BacktestConfig()).run()
    pos = res.positions
    in_trade = pos["Y"].abs() > 0
    assert in_trade.any()
    # Long one leg, short the other.
    assert (np.sign(pos.loc[in_trade, "Y"]) == -np.sign(pos.loc[in_trade, "X"])).all()
    # A truly mean-reverting spread should make money even after costs.
    assert res.equity.iloc[-1] > res.equity.iloc[0]
