import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mini_quant.portfolio import (
    NoPositiveExcessReturnError,
    efficient_frontier,
    equal_risk_contribution,
    hrp_order,
    hrp_weights,
    inverse_volatility,
    max_sharpe,
    mean_variance,
    min_variance,
    risk_budgeting,
    risk_contributions,
)

seeds = st.integers(0, 10_000)
sizes = st.integers(2, 12)


def random_market(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Daily-scale expected returns and a well-behaved covariance."""
    rng = np.random.default_rng(seed)
    loadings = rng.normal(size=(n, 3))
    corr_like = loadings @ loadings.T + np.diag(rng.uniform(0.3, 2.0, n))
    scale = rng.uniform(0.005, 0.02, n) / np.sqrt(np.diag(corr_like))
    return rng.normal(3e-4, 5e-4, n), corr_like * np.outer(scale, scale)


def assert_kkt(gradient, w, low, high, tol):
    """Optimality for a convex objective with sum(w) = 1 and bounds.

    Money cannot be moved from asset j to asset i with a gain, so every asset that can
    still be reduced has a gradient at most that of any asset that can be increased.
    """
    can_grow, can_shrink = w < high - 1e-7, w > low + 1e-7
    assert w.sum() == pytest.approx(1.0, abs=1e-10)
    assert (w >= low - 1e-12).all() and (w <= high + 1e-12).all()
    if can_grow.any() and can_shrink.any():
        assert gradient[can_shrink].max() - gradient[can_grow].min() <= tol


# --- minimum variance and mean-variance ---------------------------------------------


def test_two_asset_min_variance_closed_form():
    s1, s2, rho = 0.1, 0.2, 0.3
    cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    for bounds in [None, (0, 1)]:
        np.testing.assert_allclose(min_variance(cov, bounds), [w1, 1 - w1], atol=1e-7)


def test_min_variance_of_uncorrelated_assets_is_inverse_variance():
    np.testing.assert_allclose(
        min_variance(np.diag([1.0, 2.0, 4.0])), np.array([4, 2, 1]) / 7, atol=1e-7
    )


@settings(max_examples=40, deadline=None)
@given(seeds, sizes)
def test_bounded_solutions_satisfy_kkt(seed, n):
    mu, cov = random_market(seed, n)
    unit = np.diag(cov).mean()
    low, high = 0.02, max(0.3, 1.5 / n)
    w = min_variance(cov, (low, high)).to_numpy()
    assert_kkt(cov @ w / unit, w, low, high, tol=1e-5)
    w = mean_variance(mu, cov, risk_aversion=5.0, bounds=(0, 1)).to_numpy()
    assert_kkt((5.0 * cov @ w - mu) / (5.0 * unit), w, 0.0, 1.0, tol=1e-5)


@settings(max_examples=40, deadline=None)
@given(seeds, sizes)
def test_wide_bounds_agree_with_the_closed_form(seed, n):
    mu, cov = random_market(seed, n)
    free = mean_variance(mu, cov, 20.0, bounds=None)
    boxed = mean_variance(mu, cov, 20.0, bounds=(-50, 50))
    np.testing.assert_allclose(free, boxed, atol=1e-5)
    # The closed form: S w - mu / gamma is the same multiplier for every asset.
    gradient = 20.0 * cov @ free - mu
    assert np.ptp(gradient) < 1e-10


def test_mean_variance_limits():
    mu, cov = random_market(1, 6)
    np.testing.assert_allclose(mean_variance(mu, cov, 1e9), min_variance(cov), atol=1e-5)
    greedy = mean_variance(mu, cov, 1e-6)
    np.testing.assert_allclose(greedy, np.eye(6)[mu.argmax()], atol=1e-9)


def test_solution_does_not_depend_on_units():
    mu, cov = random_market(2, 8)
    daily, annual = max_sharpe(mu, cov), max_sharpe(mu * 252, cov * 252)
    np.testing.assert_allclose(daily, annual, atol=1e-7)
    np.testing.assert_allclose(min_variance(cov), min_variance(cov * 252), atol=1e-7)


# --- maximum Sharpe ------------------------------------------------------------------


def test_max_sharpe_closed_form_with_independent_assets():
    # w proportional to (mu - rf) / variance.
    w = max_sharpe([0.05, 0.08], np.diag([0.01, 0.04]), risk_free=0.02, bounds=None)
    np.testing.assert_allclose(w, np.array([3.0, 1.5]) / 4.5)


@settings(max_examples=40, deadline=None)
@given(seeds, sizes)
def test_bounded_max_sharpe_satisfies_kkt_and_beats_random_portfolios(seed, n):
    mu, cov = random_market(seed, n)
    mu = mu - mu.mean() + 3e-4  # at least one asset has a positive mean
    high = max(0.4, 1.5 / n)
    w = max_sharpe(mu, cov, bounds=(0, high)).to_numpy()
    ratio = (mu @ w) / np.sqrt(w @ cov @ w)
    # Gradient of -log(Sharpe): the quasi-concave ratio has the same first-order conditions.
    gradient = cov @ w / (w @ cov @ w) - mu / (mu @ w)
    assert_kkt(gradient, w, 0.0, high, tol=1e-4)

    others = np.random.default_rng(seed).dirichlet(np.ones(n), size=2000)
    others = others[others.max(axis=1) <= high]
    ratios = (others @ mu) / np.sqrt(np.einsum("ij,jk,ik->i", others, cov, others))
    assert (ratios <= ratio + 1e-9).all()


def test_max_sharpe_refuses_when_nothing_beats_cash():
    cov = np.diag([0.01, 0.02])
    for bounds in [None, (0, 1)]:
        with pytest.raises(NoPositiveExcessReturnError):
            max_sharpe([0.01, 0.02], cov, risk_free=0.03, bounds=bounds)


# --- efficient frontier ---------------------------------------------------------------


def test_unbounded_frontier_is_mertons_parabola():
    mu, cov = random_market(3, 5)
    inv, one = np.linalg.inv(cov), np.ones(5)
    a, b, c = one @ inv @ one, one @ inv @ mu, mu @ inv @ mu
    frontier = efficient_frontier(mu, cov, 10, bounds=None)
    r = frontier["return"]
    expected = (a * r**2 - 2 * b * r + c) / (a * c - b**2)
    np.testing.assert_allclose(frontier["volatility"] ** 2, expected, rtol=1e-8)


def test_long_only_frontier():
    mu, cov = random_market(4, 7)
    frontier = efficient_frontier(mu, cov, 20)
    r, vol = frontier["return"].to_numpy(), frontier["volatility"].to_numpy()
    weights = frontier.iloc[:, 2:].to_numpy()
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-9)
    assert (weights >= 0).all()
    np.testing.assert_allclose(np.diff(r), np.diff(r)[0], rtol=1e-6)  # evenly spaced targets
    np.testing.assert_allclose(weights[0], min_variance(cov), atol=1e-9)
    np.testing.assert_allclose(weights[-1], np.eye(7)[mu.argmax()], atol=1e-7)
    # Variance is an increasing, convex function of the target.
    assert (np.diff(vol**2) > 0).all() and (np.diff(vol**2, 2) > -1e-12).all()
    # No frontier point has a better Sharpe ratio than the tangency portfolio.
    w = max_sharpe(mu, cov).to_numpy()
    best = (mu @ w) / np.sqrt(w @ cov @ w)
    assert (r / vol).max() <= best + 1e-9
    assert (r / vol).max() == pytest.approx(best, rel=0.01)


def test_frontier_with_equal_expected_returns_is_one_point():
    _, cov = random_market(5, 4)
    frontier = efficient_frontier(np.full(4, 0.01), cov, 3)
    np.testing.assert_allclose(frontier.iloc[:, 2:], np.tile(min_variance(cov), (3, 1)))


# --- risk parity ----------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(seeds, st.integers(1, 40))
def test_erc_contributions_are_equal(seed, n):
    _, cov = random_market(seed, n)
    w = equal_risk_contribution(cov)
    assert (w > 0).all() and w.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(risk_contributions(w, cov, relative=True), 1 / n, rtol=1e-9)


def test_risk_budgets_are_met_even_when_very_uneven():
    _, cov = random_market(6, 4)
    budgets = np.array([0.9, 0.09, 0.009, 0.001])
    w = risk_budgeting(cov, budgets)
    np.testing.assert_allclose(risk_contributions(w, cov, relative=True), budgets, rtol=1e-8)


@pytest.mark.parametrize("rho", [-0.2, 0.0, 0.5, 0.95])
def test_erc_is_inverse_volatility_when_correlations_are_equal(rho):
    vol = np.array([0.1, 0.2, 0.3, 0.4])
    cov = (rho + (1 - rho) * np.eye(4)) * np.outer(vol, vol)
    np.testing.assert_allclose(equal_risk_contribution(cov), inverse_volatility(cov), rtol=1e-9)
    np.testing.assert_allclose(inverse_volatility(cov), (1 / vol) / (1 / vol).sum())


def test_erc_volatility_is_between_min_variance_and_equal_weight():
    # Theorem in Maillard, Roncalli & Teiletche (2010).
    for seed in range(20):
        _, cov = random_market(seed, 6)
        erc, mv = equal_risk_contribution(cov).to_numpy(), min_variance(cov).to_numpy()
        assert mv @ cov @ mv <= erc @ cov @ erc * (1 + 1e-9)
        assert erc @ cov @ erc <= np.full(6, 1 / 6) @ cov @ np.full(6, 1 / 6)


def test_risk_contributions_add_up_and_match_a_numerical_derivative():
    _, cov = random_market(7, 5)
    w = np.array([0.5, 0.4, 0.3, -0.1, -0.1])
    rc = risk_contributions(w, cov)
    assert rc.sum() == pytest.approx(np.sqrt(w @ cov @ w))
    h = 1e-6
    for i in range(5):
        up, down = w + h * np.eye(5)[i], w - h * np.eye(5)[i]
        slope = (np.sqrt(up @ cov @ up) - np.sqrt(down @ cov @ down)) / (2 * h)
        assert rc[i] == pytest.approx(w[i] * slope, rel=1e-6)


# --- hierarchical risk parity -----------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(seeds, st.integers(1, 30))
def test_hrp_is_positive_invested_and_blind_to_labels_scale(seed, n):
    _, cov = random_market(seed, n)
    w = hrp_weights(cov)
    assert (w > 0).all() and w.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(w, hrp_weights(cov * 252), rtol=1e-9)
    variance = np.diag(cov)
    diagonal = hrp_weights(np.diag(variance))
    np.testing.assert_allclose(diagonal, (1 / variance) / (1 / variance).sum(), rtol=1e-9)


def test_hrp_puts_similar_assets_together_and_splits_risk_between_groups():
    # Two unrelated pairs, given interleaved. Each pair must get half of the capital.
    labels = ["a1", "b1", "a2", "b2"]
    corr = np.eye(4)
    corr[0, 2] = corr[2, 0] = corr[1, 3] = corr[3, 1] = 0.9
    cov = pd.DataFrame(corr, index=labels, columns=labels)
    order = hrp_order(cov)
    assert {frozenset(order[:2]), frozenset(order[2:])} == {
        frozenset({"a1", "a2"}),
        frozenset({"b1", "b2"}),
    }
    np.testing.assert_allclose(hrp_weights(cov), 0.25)


def test_hrp_works_on_a_singular_matrix():
    cov = np.ones((3, 3))  # three copies of the same asset
    np.testing.assert_allclose(hrp_weights(cov).sum(), 1.0)
    with pytest.raises(ValueError, match="singular"):
        min_variance(cov, bounds=None)


# --- inputs ----------------------------------------------------------------------------


def test_labelled_expected_returns_are_aligned_by_name():
    cov = pd.DataFrame(np.diag([0.01, 0.04]), index=["a", "b"], columns=["a", "b"])
    mu = pd.Series({"b": 0.08, "a": 0.05})
    w = max_sharpe(mu, cov, bounds=None)
    assert w["a"] / w["b"] == pytest.approx(5.0 / 2.0)
    with pytest.raises(ValueError, match="labels"):
        max_sharpe(pd.Series({"a": 0.1, "c": 0.1}), cov)


def test_bad_inputs():
    cov = np.eye(3)
    with pytest.raises(ValueError, match="summing to 1"):
        min_variance(cov, (0, 0.2))
    with pytest.raises(ValueError, match="lower bound"):
        min_variance(cov, (1, 0))
    with pytest.raises(ValueError, match="square"):
        min_variance(np.ones((2, 3)))
    with pytest.raises(ValueError, match="risk_aversion"):
        mean_variance(np.ones(3), cov, 0.0)
    with pytest.raises(ValueError, match="budgets"):
        risk_budgeting(cov, [0.5, 0.5, 0.0])
    with pytest.raises(ValueError, match="cannot exceed"):
        efficient_frontier([0.1, 0.2, 0.3], cov, max_return=0.5)
