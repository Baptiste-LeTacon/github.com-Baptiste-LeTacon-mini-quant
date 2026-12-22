import math

import numpy as np
import pandas as pd
import pytest

from mini_quant.metrics import TRADING_DAYS, cagr, max_drawdown, sharpe_ratio, turnover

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


# ---------------------------------------------------------------- cagr


def test_cagr_one_year():
    # 253 daily points = 252 periods = exactly 1 year: CAGR is the total return.
    equity = pd.Series(np.linspace(100, 110, TRADING_DAYS + 1))
    assert cagr(equity) == pytest.approx(0.10)


def test_cagr_two_years_is_compounded():
    # +21% in 2 years is 10% per year (1.1 * 1.1 = 1.21), not 10.5%.
    equity = pd.Series(np.linspace(100, 121, 2 * TRADING_DAYS + 1))
    assert cagr(equity) == pytest.approx(0.10)


def test_cagr_only_depends_on_start_and_end():
    a = pd.Series([100, 50, 200, 121, 121])
    b = pd.Series([100, 110, 115, 118, 121])
    assert cagr(a, periods_per_year=2) == pytest.approx(cagr(b, periods_per_year=2))
    assert cagr(a, periods_per_year=2) == pytest.approx(0.10)


def test_cagr_loss_is_negative():
    equity = pd.Series([100, 90, 81])
    assert cagr(equity, periods_per_year=1) == pytest.approx(-0.10)


def test_cagr_undefined_cases():
    assert math.isnan(cagr(pd.Series([], dtype=float)))
    assert math.isnan(cagr(pd.Series([100.0])))
    with pytest.raises(ValueError):
        cagr(pd.Series([100, 0, 50]))


# ---------------------------------------------------------------- turnover


def test_turnover_buy_and_hold():
    # Buying on day 1 trades 1.0, then nothing: 1.0 / 4 days = 0.25.
    positions = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0]})
    assert turnover(positions) == pytest.approx(0.25)


def test_turnover_full_switch_counts_buy_and_sell():
    # Day 1: buy A (1.0). Day 2: sell A and buy B (2.0). Average = 3 / 2.
    positions = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]})
    assert turnover(positions) == pytest.approx(1.5)


def test_turnover_short_positions_use_absolute_changes():
    # 0 -> long 0.5 -> short 0.5: changes of 0.5 then 1.0.
    positions = pd.Series([0.5, -0.5])
    assert turnover(positions) == pytest.approx(0.75)


def test_turnover_nan_means_no_position():
    with_nan = pd.DataFrame({"A": [np.nan, 1.0]})
    assert turnover(with_nan) == pytest.approx(0.5)


def test_turnover_empty_is_nan():
    assert math.isnan(turnover(pd.DataFrame()))
