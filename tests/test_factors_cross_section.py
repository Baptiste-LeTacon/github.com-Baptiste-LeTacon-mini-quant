import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from mini_quant.backtest import BacktestConfig
from mini_quant.factors import (
    high_52w,
    low_volatility,
    momentum,
    rebalance_monthly,
    residual_momentum,
    short_term_reversal,
    skewness,
    to_weights,
    trend,
    volatility_target,
)
from mini_quant.factors.cross_section import month_ends, rolling_covariance
from mini_quant.fast import run_weights


def simulate(rng, n_days=300, n_assets=5, vol=0.01, drift=0.0):
    steps = drift + vol * rng.standard_normal((n_days, n_assets))
    index = pd.bdate_range("2015-01-01", periods=n_days)
    return pd.DataFrame(
        100 * np.cumprod(1 + steps, axis=0), index=index, columns=list("ABCDEFGHIJ")[:n_assets]
    )


@pytest.fixture(scope="module")
def prices():
    return simulate(np.random.default_rng(0))


# --- Signals: compared with the definition applied to one explicit window ---------


def test_signals_match_their_definition_on_one_window(prices):
    t, p = 280, prices["C"].to_numpy()
    r = np.diff(p) / p[:-1]  # r[k] is the return of day k+1, so day t is r[t-1]
    assert momentum(prices)["C"].iloc[t] == pytest.approx(p[t - 21] / p[t - 252] - 1)
    assert short_term_reversal(prices, 5)["C"].iloc[t] == pytest.approx(1 - p[t] / p[t - 5])
    assert high_52w(prices)["C"].iloc[t] == pytest.approx(p[t] / p[t - 251 : t + 1].max())
    window = r[t - 63 : t]
    vol = window.std(ddof=1) * np.sqrt(252)
    assert low_volatility(prices, 63)["C"].iloc[t] == pytest.approx(-vol)
    expected = -stats.skew(window, bias=False)
    assert skewness(prices, 63)["C"].iloc[t] == pytest.approx(expected)


def test_residual_momentum_matches_an_explicit_regression(prices):
    t, lookback, skip = 290, 252, 21
    r = prices.pct_change()
    window = slice(t - lookback + 1, t - skip + 1)
    y, m = r["B"].iloc[window], r.mean(axis=1).iloc[window]
    fit = stats.linregress(m, y)
    resid = y - fit.intercept - fit.slope * m
    actual = residual_momentum(prices, lookback, skip)["B"].iloc[t]
    assert actual == pytest.approx(fit.intercept / resid.std(ddof=1), rel=1e-8)


def test_trend_sign_and_risk_scaling():
    rng = np.random.default_rng(1)
    up = simulate(rng, 600, 1, vol=0.005, drift=0.003)["A"]
    down = simulate(rng, 600, 1, vol=0.02, drift=-0.012)["A"]
    signal = trend(pd.DataFrame({"up": up, "down": down})).iloc[-1]
    assert signal["up"] > 0 > signal["down"]
    # Sized by 1 / vol: true annual vols are 0.005 and 0.02 times sqrt(252).
    assert signal["up"] * 0.005 * np.sqrt(252) == pytest.approx(1.0, rel=0.2)
    assert -signal["up"] / signal["down"] == pytest.approx(4.0, rel=0.3)


def test_warm_up_is_nan(prices):
    assert momentum(prices).iloc[:252].isna().all().all()
    assert momentum(prices).iloc[252:].notna().all().all()
    assert high_52w(prices).iloc[:251].isna().all().all()


# --- Weights ----------------------------------------------------------------------

signal_rows = st.lists(
    st.one_of(st.floats(-1e3, 1e3).map(lambda v: round(v, 3)), st.just(float("nan"))),
    min_size=8,
    max_size=8,
)


@settings(max_examples=150, deadline=None)
@given(
    row=signal_rows,
    scheme=st.sampled_from(["rank", "quantile", "zscore"]),
    gross=st.sampled_from([0.5, 1.0, 2.0]),
)
def test_neutrality_and_gross_exposure(row, scheme, gross):
    signal = pd.DataFrame([row])
    values = np.array(row)
    informative = len(np.unique(values[~np.isnan(values)])) >= 2
    ls = to_weights(signal, scheme, True, gross).to_numpy()[0]
    lo = to_weights(signal, scheme, False, gross).to_numpy()[0]
    assert ls.sum() == pytest.approx(0.0, abs=1e-12)
    assert np.abs(ls).sum() == pytest.approx(gross if informative else 0.0)
    assert lo.sum() == pytest.approx(gross if informative else 0.0)
    assert (lo >= 0).all()
    assert (ls[np.isnan(values)] == 0).all() and (lo[np.isnan(values)] == 0).all()
    # A higher signal never gets a lower weight.
    order = np.argsort(values[~np.isnan(values)])
    assert (np.diff(ls[~np.isnan(values)][order]) >= -1e-12).all()


def test_weights_by_hand():
    signal = pd.DataFrame([[1.0, 2.0, 3.0, 100.0]])
    # Centred ranks -1.5, -0.5, 0.5, 1.5 have absolute sum 4.
    np.testing.assert_allclose(to_weights(signal, "rank"), [[-0.375, -0.125, 0.125, 0.375]])
    np.testing.assert_allclose(to_weights(signal, "rank", False), [[0, 0, 0.25, 0.75]])
    np.testing.assert_allclose(to_weights(signal, "quantile"), [[-0.5, 0, 0, 0.5]])
    np.testing.assert_allclose(
        to_weights(signal, "quantile", quantile=0.5), [[-0.25, -0.25, 0.25, 0.25]]
    )
    # z-score weights are proportional to the distance to the mean, 26.5.
    np.testing.assert_allclose(
        to_weights(signal, "zscore"), [np.array([-25.5, -24.5, -23.5, 73.5]) / 147]
    )
    # Tied for the top place: both are held, whatever the column order.
    np.testing.assert_allclose(
        to_weights(pd.DataFrame([[3.0, 1.0, 3.0, 2.0]]), "quantile"), [[0.25, -0.5, 0.25, 0]]
    )


def test_signed_scheme_leaves_the_short_part_in_cash():
    signal = pd.DataFrame([[1.0, -3.0]])
    np.testing.assert_allclose(to_weights(signal, "signed"), [[0.25, -0.75]])
    np.testing.assert_allclose(to_weights(signal, "signed", False), [[0.25, 0.0]])


def test_to_weights_rejects_bad_input():
    signal = pd.DataFrame([[1.0, 2.0]])
    for kwargs in ({"scheme": "best"}, {"gross": 0.0}, {"quantile": 0.6}):
        with pytest.raises(ValueError):
            to_weights(signal, **kwargs)


# --- Monthly rebalancing ----------------------------------------------------------


def test_rebalance_monthly_uses_last_day_present_in_the_data():
    # 31 January 2020 is missing (say, a holiday), so the 30th is the month end.
    index = pd.DatetimeIndex(["2020-01-29", "2020-01-30", "2020-02-03", "2020-02-28", "2020-03-02"])
    out = rebalance_monthly(pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=index))
    assert out["A"].tolist() == [0.0, 2.0, 2.0, 4.0, 4.0]


def test_unfinished_month_is_not_a_month_end():
    index = pd.bdate_range("2020-01-01", "2020-04-30")
    full = month_ends(index)
    assert full.sum() == 4 and full[-1]
    for n in range(1, len(index)):
        np.testing.assert_array_equal(month_ends(index[:n]), full[:n])


# --- Volatility target ------------------------------------------------------------


def test_rolling_covariance_matches_explicit_windows(prices):
    r = prices.pct_change().to_numpy()
    cov = rolling_covariance(prices, 63)
    assert np.isnan(cov[62]).all()
    for t in (63, 64, 200, 299):
        window = r[t - 62 : t + 1]
        np.testing.assert_allclose(cov[t], window.T @ window * 252 / 63, rtol=1e-9)


def test_realised_volatility_is_near_target():
    # Correlated assets with very different volatilities, constant over time.
    rng = np.random.default_rng(3)
    n_days = 4000
    common = rng.standard_normal((n_days, 1))
    noise = rng.standard_normal((n_days, 4))
    steps = (0.6 * common + 0.8 * noise) * np.array([0.004, 0.008, 0.015, 0.025])
    index = pd.bdate_range("2000-01-01", periods=n_days)
    prices = pd.DataFrame(100 * np.cumprod(1 + steps, axis=0), index=index, columns=list("ABCD"))
    raw = pd.DataFrame(
        np.tile([0.4, 0.3, -0.2, 0.1], (n_days, 1)), index=index, columns=list("ABCD")
    )
    free = BacktestConfig(commission_bps=0.0, slippage_bps=0.0)
    scaled = volatility_target(raw, prices, target=0.10, max_leverage=10)
    realised = run_weights(prices, scaled, free).returns.iloc[100:].std() * np.sqrt(252)
    # Dividing by an estimated volatility overshoots a little: for Gaussian returns
    # E[sigma^2 / estimate^2] = 63 / 61, so the expected value is 10% * sqrt(63 / 61).
    # The sampling error of a volatility over 3900 days is 1 / sqrt(2 * 3900) = 1.1%.
    assert realised == pytest.approx(0.10 * np.sqrt(63 / 61), rel=0.035)


def test_leverage_cap_and_warm_up(prices):
    raw = pd.DataFrame(0.2, index=prices.index, columns=prices.columns)
    capped = volatility_target(raw, prices, target=5.0, max_leverage=1.5)
    assert (capped.iloc[:63] == 0).all().all()
    np.testing.assert_allclose(capped.iloc[63:].abs().sum(axis=1), 1.5)
    flat = volatility_target(raw * 0, prices)
    assert (flat == 0).all().all()
