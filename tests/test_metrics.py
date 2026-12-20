import math

import numpy as np
import pandas as pd
import pytest

from mini_quant.metrics import TRADING_DAYS, max_drawdown, sharpe_ratio

# ---------------------------------------------------------------- max_drawdown


def test_max_drawdown_simple():
    # Peak 120, trough 90 afterwards: 90 / 120 - 1 = -25%.
    equity = pd.Series([100, 120, 90, 130])
    assert max_drawdown(equity) == pytest.approx(-0.25)


def test_max_drawdown_picks_the_largest_of_several():
    # Drops: 100 -> 80 (-20%), then 150 -> 90 (-40%).
    equity = pd.Series([100, 80, 150, 90, 160])
    assert max_drawdown(equity) == pytest.approx(-0.40)


def test_max_drawdown_rising_curve_is_zero():
    assert max_drawdown(pd.Series([100, 101, 105, 110])) == 0.0


def test_max_drawdown_measured_from_peak_not_start():
    # Never below the start (100), but 200 -> 150 is still a 25% drawdown.
    equity = pd.Series([100, 200, 150])
    assert max_drawdown(equity) == pytest.approx(-0.25)


def test_max_drawdown_ignores_nan():
    equity = pd.Series([100, np.nan, 120, 90])
    assert max_drawdown(equity) == pytest.approx(-0.25)


def test_max_drawdown_empty_is_nan():
    assert math.isnan(max_drawdown(pd.Series([], dtype=float)))


def test_max_drawdown_rejects_non_positive_equity():
    with pytest.raises(ValueError):
        max_drawdown(pd.Series([100, 0, 50]))


# ---------------------------------------------------------------- sharpe_ratio


def test_sharpe_matches_hand_computation():
    returns = pd.Series([0.01, -0.005, 0.02, 0.0, 0.003])
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    assert sharpe_ratio(returns) == pytest.approx(expected)


def test_sharpe_subtracts_daily_risk_free():
    returns = pd.Series([0.01, -0.005, 0.02, 0.0, 0.003])
    rf_annual = 0.04
    rf_daily = (1 + rf_annual) ** (1 / TRADING_DAYS) - 1
    excess = returns - rf_daily
    expected = excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS)
    assert sharpe_ratio(returns, risk_free=rf_annual) == pytest.approx(expected)
    # A positive risk-free rate can only lower the Sharpe ratio.
    assert sharpe_ratio(returns, risk_free=rf_annual) < sharpe_ratio(returns)


def test_sharpe_periods_per_year():
    returns = pd.Series([0.02, -0.01, 0.03, 0.01])
    monthly = sharpe_ratio(returns, periods_per_year=12)
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(12)
    assert monthly == pytest.approx(expected)


def test_sharpe_sign_follows_mean():
    assert sharpe_ratio(pd.Series([0.01, 0.02, -0.005])) > 0
    assert sharpe_ratio(pd.Series([-0.01, -0.02, 0.005])) < 0


def test_sharpe_ignores_nan():
    # The first value of prices.pct_change() is always NaN.
    with_nan = pd.Series([np.nan, 0.01, -0.005, 0.02])
    assert sharpe_ratio(with_nan) == pytest.approx(sharpe_ratio(with_nan.dropna()))


@pytest.mark.parametrize(
    "returns",
    [
        pd.Series([], dtype=float),  # nothing to measure
        pd.Series([0.01]),  # one point: no standard deviation
        pd.Series([0.001] * 10),  # zero volatility
    ],
)
def test_sharpe_undefined_cases_return_nan(returns):
    assert math.isnan(sharpe_ratio(returns))
