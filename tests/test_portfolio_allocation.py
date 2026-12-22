import numpy as np
import pandas as pd
import pytest

from mini_quant.portfolio import min_variance, rebalance_dates, rebalance_weights, sample_covariance

METHODS = ["equal_weight", "inverse_volatility", "min_variance", "max_sharpe", "risk_parity", "hrp"]


@pytest.fixture(scope="module")
def prices():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-01", periods=300)
    market = rng.normal(0.0005, 0.008, (300, 1))
    r = market + rng.normal(0, 1, (300, 4)) * [0.005, 0.01, 0.015, 0.02]
    return pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=dates, columns=list("ABCD"))


def test_rebalance_dates_are_the_last_present_day_of_each_month():
    # 2021-05-31 is a Monday: drop it, as for a market holiday. January ends on a Sunday.
    dates = pd.bdate_range("2021-01-04", "2021-06-10").drop("2021-05-31")
    expected = ["2021-01-29", "2021-02-26", "2021-03-31", "2021-04-30", "2021-05-28", "2021-06-10"]
    assert list(rebalance_dates(dates)) == list(pd.to_datetime(expected))
    local = dates.tz_localize("America/New_York")
    assert list(rebalance_dates(local).tz_localize(None)) == list(pd.to_datetime(expected))
    assert list(rebalance_dates(dates, "D")) == list(dates)
    assert list(rebalance_dates(dates, "QE")) == list(pd.to_datetime(["2021-03-31", "2021-06-10"]))


@pytest.mark.parametrize("method", METHODS)
def test_future_prices_never_change_past_weights(prices, method):
    full = rebalance_weights(prices, method, lookback=60)
    rng = np.random.default_rng(1)
    for cut in [100, 173, 250]:
        changed = prices.copy()
        changed.iloc[cut + 1 :] *= rng.uniform(0.5, 2.0, changed.iloc[cut + 1 :].shape)
        other = rebalance_weights(changed, method, lookback=60)
        pd.testing.assert_frame_equal(other.iloc[: cut + 1], full.iloc[: cut + 1])
        # The test has teeth: later weights do change (equal weights cannot).
        if method != "equal_weight":
            assert not np.allclose(other.iloc[cut + 1 :], full.iloc[cut + 1 :])


def test_the_close_of_the_rebalancing_day_is_used(prices):
    date = rebalance_dates(prices.index)[6]
    changed = prices.copy()
    changed.loc[date, "A"] *= 1.2
    before = rebalance_weights(prices, "min_variance", lookback=60).loc[date]
    after = rebalance_weights(changed, "min_variance", lookback=60).loc[date]
    assert after["A"] < before["A"]


@pytest.mark.parametrize("method", METHODS)
def test_shape_warm_up_and_constant_targets(prices, method):
    w = rebalance_weights(prices, method, lookback=60)
    assert w.index.equals(prices.index) and w.columns.equals(prices.columns)
    dates = rebalance_dates(prices.index)
    first = next(d for d in dates if prices.index.get_loc(d) >= 60)
    assert (w.loc[: first - pd.Timedelta(days=1)] == 0).all(axis=None)
    invested = w.loc[first:]
    expected = pd.Series(1.0, index=invested.index)
    if method == "max_sharpe":
        # Cash after the months when the mean return of every asset was negative.
        means = prices.pct_change().rolling(60).mean().loc[dates[dates >= first]]
        expected = (means.max(axis=1) > 0).astype(float).reindex(invested.index).ffill()
    np.testing.assert_allclose(invested.sum(axis=1), expected, atol=1e-9)
    assert (invested >= 0).all(axis=None)
    moved = invested.diff().iloc[1:].abs().sum(axis=1) > 0
    assert moved[moved].index.isin(dates).all()


def test_first_window_needs_exactly_lookback_plus_one_prices(prices):
    date = rebalance_dates(prices.index)[2]
    position = prices.index.get_loc(date)  # position + 1 prices, position returns
    assert rebalance_weights(prices, "equal_weight", lookback=position).loc[date].sum() == 1
    assert rebalance_weights(prices, "equal_weight", lookback=position + 1).loc[date].sum() == 0


def test_weights_match_the_optimiser_run_by_hand(prices):
    date = rebalance_dates(prices.index)[7]
    window = prices.loc[:date].pct_change().iloc[-60:]
    w = rebalance_weights(prices, "min_variance", 60, covariance="sample", max_weight=0.5)
    expected = min_variance(sample_covariance(window), (0, 0.5))
    pd.testing.assert_series_equal(w.loc[date], expected, check_names=False)
    assert w.max(axis=None) <= 0.5


def test_custom_method_receives_the_right_window(prices):
    windows = []

    def only_a(window):
        windows.append(window)
        return pd.Series({"A": 1.0})

    w = rebalance_weights(prices, only_a, lookback=60)
    assert (w[["B", "C", "D"]] == 0).all(axis=None) and w["A"].iloc[-1] == 1
    dates = rebalance_dates(prices.index)
    assert all(len(x) == 60 and x.index[-1] in dates for x in windows)


def test_asset_enters_only_after_a_full_window(prices):
    late = prices.copy()
    late.iloc[:150, 3] = np.nan
    w = rebalance_weights(late, "risk_parity", lookback=60)
    used = w.index[w["D"] > 0]
    assert late.index.get_loc(used[0]) >= 150 + 60
    invested = w[w.sum(axis=1) > 0]
    np.testing.assert_allclose(invested.sum(axis=1), 1.0)


def test_constant_asset_is_left_out(prices):
    frame = prices.assign(D=100.0)
    w = rebalance_weights(frame, "inverse_volatility", lookback=60)
    assert (w["D"] == 0).all() and w.iloc[-1].sum() == pytest.approx(1.0)


def test_max_sharpe_goes_to_cash_when_everything_falls(prices):
    trend = np.exp(-0.02 * np.arange(len(prices)))
    w = rebalance_weights(prices.mul(trend, axis=0), "max_sharpe", lookback=60)
    assert (w == 0).all(axis=None)


def test_bad_inputs(prices):
    with pytest.raises(ValueError, match="method"):
        rebalance_weights(prices, "magic")
    with pytest.raises(ValueError, match="covariance"):
        rebalance_weights(prices, "hrp", covariance="magic")
    with pytest.raises(ValueError, match="rebalance"):
        rebalance_weights(prices, rebalance="M5")
    with pytest.raises(ValueError, match="sorted"):
        rebalance_weights(prices.iloc[::-1])
    with pytest.raises(ValueError, match="positive"):
        rebalance_weights(prices - 1000)
    with pytest.raises(ValueError, match="only applies"):
        rebalance_weights(prices, "hrp", max_weight=0.5)
