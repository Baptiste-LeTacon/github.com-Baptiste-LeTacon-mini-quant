import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mini_quant.portfolio import View, black_litterman_posterior, implied_returns, mean_variance

# Data of He & Litterman (1999), tables 1 and 2: annual volatility (%), market weight (%)
# and correlations of seven equity markets.
COUNTRIES = ["AU", "CA", "FR", "DE", "JP", "UK", "US"]
VOLATILITY = np.array([16.0, 20.3, 24.8, 27.1, 21.0, 20.0, 18.7]) / 100
MARKET = pd.Series([1.6, 2.2, 5.2, 5.5, 11.6, 12.4, 61.5], index=COUNTRIES) / 100
UPPER = [
    [0.488, 0.478, 0.515, 0.439, 0.512, 0.491],
    [0.664, 0.655, 0.310, 0.608, 0.779],
    [0.861, 0.355, 0.783, 0.668],
    [0.354, 0.777, 0.653],
    [0.405, 0.306],
    [0.652],
]


@pytest.fixture(scope="module")
def world():
    corr = np.eye(7)
    for i, row in enumerate(UPPER):
        corr[i, i + 1 :] = corr[i + 1 :, i] = row
    cov = corr * np.outer(VOLATILITY, VOLATILITY)
    return pd.DataFrame(cov, index=COUNTRIES, columns=COUNTRIES)


def test_implied_returns_published_values(world):
    pi = implied_returns(world, MARKET, risk_aversion=2.5) * 100
    np.testing.assert_allclose(pi, [3.9, 6.9, 8.4, 9.0, 4.3, 6.8, 7.6], atol=0.051)


def test_german_view_published_values(world):
    # Their first view: Germany beats the rest of Europe (by market weight) by 5%.
    europe = MARKET[["FR", "UK"]] / MARKET[["FR", "UK"]].sum()
    view = View({"DE": 1.0, "FR": -europe["FR"], "UK": -europe["UK"]}, 0.05)
    result = black_litterman_posterior(world, implied_returns(world, MARKET), [view], tau=0.05)
    expected = [4.3, 7.6, 9.3, 11.0, 4.5, 7.0, 8.1]
    np.testing.assert_allclose(result.expected_returns * 100, expected, atol=0.051)


def test_market_portfolio_is_optimal_for_the_implied_returns(world):
    pi = implied_returns(world, MARKET, 2.5)
    np.testing.assert_allclose(mean_variance(pi, world, 2.5, bounds=None), MARKET, atol=1e-10)


def test_without_views_the_posterior_is_the_prior(world):
    pi = implied_returns(world, MARKET)
    for views in [[], [View({"US": 1.0}, 0.5, confidence=0.0)]]:
        result = black_litterman_posterior(world, pi, views, tau=0.1)
        np.testing.assert_allclose(result.expected_returns, pi)
        np.testing.assert_allclose(result.covariance, 1.1 * world)


def test_certain_views_are_satisfied_exactly(world):
    views = [View({"DE": 1.0, "FR": -1.0}, 0.04, 1.0), View({"JP": 1.0}, 0.01, 1.0)]
    result = black_litterman_posterior(world, implied_returns(world, MARKET), views)
    mu = result.expected_returns
    assert mu["DE"] - mu["FR"] == pytest.approx(0.04)
    assert mu["JP"] == pytest.approx(0.01)
    # Certain about the mean: only the risk of the return itself is left.
    assert result.covariance.loc["JP", "JP"] == pytest.approx(world.loc["JP", "JP"])


@settings(max_examples=40, deadline=None)
@given(st.floats(0.01, 1.0), st.floats(0.001, 1.0), st.integers(0, 1000))
def test_confidence_is_the_fraction_of_the_way_to_the_view(confidence, tau, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(4, 4))
    cov, pi, p = a @ a.T + 0.1 * np.eye(4), rng.normal(size=4), rng.normal(size=4)
    view = View(dict(enumerate(p)), 1.5, confidence)
    mu = black_litterman_posterior(cov, pi, [view], tau).expected_returns
    assert p @ mu == pytest.approx(p @ pi + confidence * (1.5 - p @ pi), abs=1e-8)


def test_posterior_matches_the_precision_form(world):
    # Same posterior by the other route: add the precisions of the prior and of the views.
    pi, tau = implied_returns(world, MARKET), 0.05
    views = [View({"US": 1.0, "JP": -1.0}, 0.06, 0.3), View({"CA": 1.0}, 0.02, 0.7)]
    p = np.zeros((2, 7))
    p[0, 6], p[0, 4], p[1, 1] = 1.0, -1.0, 1.0
    prior_precision = np.linalg.inv(tau * world.to_numpy())
    spread = np.diag(p @ (tau * world.to_numpy()) @ p.T)
    omega_inv = np.diag([0.3 / 0.7, 0.7 / 0.3] / spread)
    m = np.linalg.inv(prior_precision + p.T @ omega_inv @ p)
    mean = m @ (prior_precision @ pi.to_numpy() + p.T @ omega_inv @ [0.06, 0.02])
    result = black_litterman_posterior(world, pi, views, tau)
    np.testing.assert_allclose(result.expected_returns, mean, rtol=1e-9)
    np.testing.assert_allclose(result.covariance, world + m, rtol=1e-9)


def test_bad_inputs(world):
    pi = implied_returns(world, MARKET)
    with pytest.raises(ValueError, match="unknown asset"):
        black_litterman_posterior(world, pi, [View({"XX": 1.0}, 0.1)])
    with pytest.raises(ValueError, match="contradictory"):
        certain = [View({"US": 1.0}, 0.1, 1.0), View({"US": 1.0}, 0.2, 1.0)]
        black_litterman_posterior(world, pi, certain)
    with pytest.raises(ValueError, match="confidence"):
        View({"US": 1.0}, 0.1, 1.5)
    with pytest.raises(ValueError, match="at least one"):
        View({}, 0.1)
