import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mini_quant.factors import (
    factor_regression,
    forward_returns,
    ic_decay,
    information_coefficient,
    mean_tstat,
    momentum,
    quantile_returns,
    rolling_beta,
)


def to_prices(returns):
    index = pd.bdate_range("2010-01-01", periods=len(returns))
    return pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=index)


def test_forward_returns_by_hand():
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0, 60.5]})
    # Seen at row 0, bought at row 1, sold at row 2.
    np.testing.assert_allclose(forward_returns(prices)["A"], [0.10, -0.5, np.nan, np.nan])
    np.testing.assert_allclose(forward_returns(prices, delay=0)["A"], [0.1, 0.1, -0.5, np.nan])
    np.testing.assert_allclose(forward_returns(prices, 2)["A"], [-0.45, np.nan, np.nan, np.nan])


def test_ic_is_one_for_a_perfect_forecast_and_equals_scipy():
    rng = np.random.default_rng(0)
    prices = to_prices(rng.normal(0, 0.01, (60, 12)))
    future = forward_returns(prices)
    assert information_coefficient(np.exp(50 * future), prices).series.min() == pytest.approx(1.0)
    assert information_coefficient(-future, prices).mean == pytest.approx(-1.0)

    signal = pd.DataFrame(rng.integers(0, 5, prices.shape), index=prices.index).astype(float)
    signal.iloc[7, :3] = np.nan
    ic = information_coefficient(signal, prices).series
    for t in (3, 7, 40):
        expected = stats.spearmanr(signal.iloc[t], future.iloc[t], nan_policy="omit").statistic
        assert ic.iloc[t] == pytest.approx(float(expected))


def test_mean_ic_matches_the_theory_for_correlated_normals():
    # For n pairs of normals with correlation rho, the expected Spearman correlation is
    # 6 / (pi (n+1)) * (asin(rho) + (n-2) asin(rho/2)) (Moran, 1948).
    rng = np.random.default_rng(1)
    n_days, n, rho = 3000, 20, 0.3
    r = rng.standard_normal((n_days, n))
    signal = np.full((n_days, n), np.nan)
    # Row t forecasts the return from t+1 to t+2.
    signal[:-2] = rho * r[2:] + np.sqrt(1 - rho**2) * rng.standard_normal((n_days - 2, n))
    prices = to_prices(0.01 * r)
    ic = information_coefficient(pd.DataFrame(signal, index=prices.index), prices)
    theory = 6 / (np.pi * (n + 1)) * (np.arcsin(rho) + (n - 2) * np.arcsin(rho / 2))
    assert ic.n_obs == n_days - 2
    assert abs(ic.mean - theory) < 4 * ic.std / np.sqrt(ic.n_obs)


def test_planted_momentum_is_found_and_noise_is_not():
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.01, (1500, 20))
    drift = np.linspace(-0.001, 0.001, 20)  # winners keep winning
    planted = to_prices(noise + drift)
    pure = to_prices(noise)
    found = information_coefficient(momentum(planted), planted, horizon=21)
    nothing = information_coefficient(momentum(pure), pure, horizon=21)
    assert found.mean > 0.15 and found.t_stat > 5
    assert abs(nothing.mean) < 0.08 and abs(nothing.t_stat) < 2.6
    # The drift is permanent, so a longer horizon only improves the signal/noise ratio.
    decay = ic_decay(momentum(planted), planted, horizons=(1, 5, 21))
    assert decay["mean_ic"].is_monotonic_increasing
    assert decay.loc[21, "mean_ic"] == pytest.approx(found.mean)

    means = quantile_returns(momentum(planted), planted, 5).mean()
    assert means[["Q1", "Q2", "Q3", "Q4", "Q5"]].is_monotonic_increasing
    # True drifts: the 4 best assets average 0.00084, the 4 worst the opposite.
    assert means["spread"] == pytest.approx(0.00168, abs=4 * 0.01 * np.sqrt(2 / 4 / 1247))


def test_newey_west_matches_the_formula():
    rng = np.random.default_rng(3)
    x = np.convolve(rng.standard_normal(405), np.ones(6), mode="valid") + 0.3
    n, lags = len(x), 7
    e = x - x.mean()
    s = e @ e / n
    for lag in range(1, lags + 1):
        s += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    assert mean_tstat(pd.Series(x), lags) == pytest.approx(x.mean() / np.sqrt(s / n))
    # Positive autocorrelation must lower the t-stat compared with the naive one.
    assert mean_tstat(pd.Series(x), lags) < 0.6 * mean_tstat(pd.Series(x), 0)
    assert np.isnan(mean_tstat(pd.Series([1.0, 1.0, 1.0, 1.0])))


def test_quantile_returns_by_hand():
    prices = pd.DataFrame([[1.0] * 4, [1.0] * 4, [1.1, 1.2, 1.3, 1.4]])
    signal = pd.DataFrame([[4.0, 3.0, 2.0, 1.0]] * 3)
    first = quantile_returns(signal, prices, n_quantiles=2).iloc[0]
    assert first["Q1"] == pytest.approx(0.35)
    assert first["Q2"] == pytest.approx(0.15)
    assert first["spread"] == pytest.approx(-0.20)


def test_regression_recovers_known_coefficients():
    rng = np.random.default_rng(4)
    index = pd.bdate_range("2010-01-01", periods=5000)
    f = pd.DataFrame(rng.normal(0, 0.01, (5000, 2)), index=index, columns=["mkt", "mom"])
    exact = 0.0002 + 1.2 * f["mkt"] - 0.4 * f["mom"]
    res = factor_regression(exact, f)
    assert res.alpha == pytest.approx(0.0002 * 252)
    np.testing.assert_allclose(res.betas, [1.2, -0.4])
    assert res.r2 == pytest.approx(1.0)

    noisy = exact + rng.normal(0, 0.005, 5000)
    res = factor_regression(noisy, f)
    # Standard errors: 0.005 / sqrt(5000) for alpha, divided by 0.01 for the betas.
    assert res.alpha / 252 == pytest.approx(0.0002, abs=4 * 0.005 / np.sqrt(5000))
    np.testing.assert_allclose(res.betas, [1.2, -0.4], atol=4 * 0.5 / np.sqrt(5000))
    # Explained variance: (1.2^2 + 0.4^2) * 1e-4 against 0.25e-4 of noise.
    assert res.r2 == pytest.approx(1.6 / 1.85, abs=0.02)
    # The t-stat of beta should be near beta / (0.5 / sqrt(5000)).
    assert res.beta_t["mkt"] == pytest.approx(1.2 / (0.5 / np.sqrt(5000)), rel=0.1)
    assert res.n_obs == 5000


def test_regression_rejects_unusable_factors():
    y = pd.Series(np.random.default_rng(5).normal(size=50))
    f = pd.DataFrame({"a": y * 2 + 1, "b": y * 4 + 2})
    with pytest.raises(ValueError, match="collinear"):
        factor_regression(y, f)
    with pytest.raises(ValueError, match="enough"):
        factor_regression(y.iloc[:3], f[["a"]])


def test_rolling_beta_follows_a_change_of_exposure():
    b = pd.Series(np.random.default_rng(6).normal(0, 0.01, 400))
    r = 0.001 + b * np.where(np.arange(400) < 200, 1.7, -0.5)
    beta = rolling_beta(r, b, window=60)
    assert beta.iloc[:59].isna().all()
    np.testing.assert_allclose(beta.iloc[59:200], 1.7)
    np.testing.assert_allclose(beta.iloc[259:], -0.5)
