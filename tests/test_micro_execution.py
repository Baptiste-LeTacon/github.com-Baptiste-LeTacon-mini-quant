from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
from scipy.optimize import minimize

from mini_quant.microstructure import (
    ExecutionParams,
    efficient_frontier,
    evaluate_schedule,
    optimal_schedule,
    simulate_shortfall,
    twap_schedule,
    urgency,
)

PARAMS = ExecutionParams()


@pytest.mark.parametrize("risk_aversion", [0.0, 1e-7, 1e-6, 1e-5])
@pytest.mark.parametrize("n_intervals", [5, 20])
def test_closed_form_matches_numerical_minimum(risk_aversion, n_intervals):
    """Minimise E + lambda V directly, from a random start, with no sinh involved."""
    p = replace(PARAMS, n_intervals=n_intervals)

    def objective(free_fractions):
        fractions = np.append(free_fractions, 1.0 - free_fractions.sum())
        s = evaluate_schedule(p, fractions * p.shares)
        return (s.expected_cost + risk_aversion * s.variance) / 1e5

    start = np.random.default_rng(0).dirichlet(np.ones(n_intervals))[:-1]
    best = minimize(objective, start, method="BFGS", options={"gtol": 1e-7})
    closed = optimal_schedule(p, risk_aversion)
    np.testing.assert_allclose(closed.trades[:-1] / p.shares, best.x, atol=1e-4)
    assert objective(closed.trades[:-1] / p.shares) <= best.fun + 1e-9


@pytest.mark.parametrize("risk_aversion", [0.0, 1e-6, 1e-5])
def test_monte_carlo_matches_cost_and_variance(risk_aversion):
    schedule = optimal_schedule(PARAMS, risk_aversion)
    n = 100_000
    simulated = simulate_shortfall(schedule, n, np.random.default_rng(1))
    assert simulated.mean == pytest.approx(schedule.expected_cost, abs=4 * simulated.standard_error)
    # The shortfall is Gaussian: relative error of its sample variance is sqrt(2 / n).
    assert simulated.variance == pytest.approx(schedule.variance, rel=4 * np.sqrt(2 / n))


def test_twap_cost_by_hand():
    """Known expressions for equal slices (Almgren & Chriss, 2000, section 2)."""
    p, n = PARAMS, PARAMS.n_intervals
    s = twap_schedule(p)
    x, t = p.shares, p.horizon
    expected = 0.5 * p.gamma * x**2 + p.epsilon * x + p.eta_tilde * x**2 / t
    assert s.expected_cost == pytest.approx(expected)
    assert s.variance == pytest.approx(p.sigma**2 * x**2 * t * (1 - 1 / n) * (1 - 1 / (2 * n)) / 3)


def test_trajectory_tends_to_twap_as_risk_aversion_vanishes():
    twap = twap_schedule(PARAMS).holdings
    gaps = [
        np.abs(optimal_schedule(PARAMS, lam).holdings - twap).max() / PARAMS.shares
        for lam in (1e-6, 1e-8, 1e-10, 1e-14, 1e-30, 0.0)
    ]
    assert all(a > b for a, b in pairwise(gaps[:4]))
    # The first correction is linear in lambda.
    assert gaps[1] / gaps[2] == pytest.approx(100, rel=0.02)
    assert max(gaps[4:]) < 1e-12


def test_extreme_risk_aversion_sells_at_once_without_overflow():
    s = optimal_schedule(replace(PARAMS, n_intervals=2000, gamma=0.0), 1e6)
    assert np.isfinite(s.holdings).all()
    assert s.trades[0] == pytest.approx(PARAMS.shares)


def test_trajectory_properties_and_kappa_definition():
    s = optimal_schedule(PARAMS, 1e-6)
    assert s.holdings[0] == PARAMS.shares and s.holdings[-1] == 0.0
    assert (np.diff(s.trades) < 0).all()  # front-loaded
    kappa, tau = urgency(PARAMS, 1e-6), PARAMS.tau
    left = 2 / tau**2 * (np.cosh(kappa * tau) - 1)
    assert left == pytest.approx(1e-6 * PARAMS.sigma**2 / PARAMS.eta_tilde)


def test_efficient_frontier_is_decreasing_and_convex():
    f = efficient_frontier(PARAMS, np.geomspace(1e-8, 1e-4, 30))
    cost, variance = f["expected_cost"].to_numpy(), f["std"].to_numpy() ** 2
    assert (np.diff(cost) > 0).all() and (np.diff(variance) < 0).all()
    # At an optimum the frontier has slope dE/dV = -lambda, so each chord slope
    # must lie between the risk aversions of its two ends.
    slope = -np.diff(cost) / np.diff(variance)
    assert (slope > f.index[:-1]).all() and (slope < f.index[1:]).all()


def test_bad_input():
    with pytest.raises(ValueError, match="eta"):
        ExecutionParams(gamma=1e-5)
    with pytest.raises(ValueError):
        ExecutionParams(shares=0)
    with pytest.raises(ValueError):
        optimal_schedule(PARAMS, -1.0)
    with pytest.raises(ValueError, match="add up"):
        evaluate_schedule(PARAMS, np.ones(5))
    with pytest.raises(ValueError, match="expected 5"):
        evaluate_schedule(PARAMS, np.ones(3))
