from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from mini_quant.microstructure import (
    MarketMakingParams,
    compare_market_makers,
    optimal_spread,
    reservation_price,
    simulate_market_maker,
)

PAPER = MarketMakingParams()  # s=100, T=1, sigma=2, dt=0.005, gamma=0.1, k=1.5, A=140


def expected_utility(cash, inventory, mid, time_left, gamma, sigma):
    """E[-exp(-gamma * (cash + inventory * S_T))], by Gauss-Hermite quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(60)
    s_final = mid + sigma * np.sqrt(time_left) * x
    return np.sum(w * -np.exp(-gamma * (cash + inventory * s_final - 100 * inventory)))


@pytest.mark.parametrize("q", [-3, 0, 4])
def test_quotes_solve_the_utility_problem(q):
    """Recover both formulas from the definition: indifference, then best margin."""
    gamma, sigma, k, mid, time_left = 0.1, 2.0, 1.5, 100.0, 0.7

    # Shifting all prices by 100 changes nothing, and avoids huge exponents.
    def utility(cash, inventory):
        return expected_utility(cash, inventory, mid, time_left, gamma, sigma)

    now = utility(0.0, q)
    # Price at which buying (selling) one more unit leaves the utility unchanged.
    buy = brentq(lambda p: utility(-(p - 100), q + 1) - now, 80, 120, xtol=1e-10)
    sell = brentq(lambda p: utility(p - 100, q - 1) - now, 80, 120, xtol=1e-10)
    assert reservation_price(mid, q, time_left, gamma, sigma) == pytest.approx(
        (buy + sell) / 2, abs=1e-6
    )

    # The best margin beyond indifference maximises fill rate x utility gain.
    best = minimize_scalar(
        lambda m: -np.exp(-k * m) * (1 - np.exp(-gamma * m)),
        bounds=(0, 10),
        method="bounded",
        options={"xatol": 1e-9},
    )
    assert optimal_spread(time_left, gamma, sigma, k) == pytest.approx(
        sell - buy + 2 * best.x, abs=1e-5
    )


def test_spread_limits():
    assert optimal_spread(1.0, 1e-9, 2.0, 1.5) == pytest.approx(2 / 1.5, rel=1e-6)
    assert optimal_spread(0.0, 0.1, 2.0, 1.5) < optimal_spread(1.0, 0.1, 2.0, 1.5)


def test_symmetric_maker_matches_exact_moments():
    """With constant quotes, fills are independent coin flips, so all is known.

    Let h be the half-spread, N the number of steps and p the fill probability::

        E[PnL]   = 2 N p h
        Var[PnL] = 2 N p (1-p) h^2 + sigma^2 dt * 2 p (1-p) * N (N+1) / 2
        Var[q_i] = 2 p (1-p) i
    """
    n_paths = 20_000
    result = simulate_market_maker(PAPER, "symmetric", n_paths, rng=np.random.default_rng(0))
    n, h = PAPER.n_steps, result.average_spread / 2
    p = 140 * np.exp(-1.5 * h) * 0.005
    assert 0 < p < 1
    variance = 2 * n * p * (1 - p) * h**2 + 4 * 0.005 * p * (1 - p) * n * (n + 1)

    assert result.pnl_mean == pytest.approx(2 * n * p * h, abs=4 * np.sqrt(variance / n_paths))
    # The PnL has fat tails (random inventory times price), so its standard error
    # comes from the sample fourth moment.
    centred = result.pnl - result.pnl.mean()
    error = np.sqrt((np.mean(centred**4) - np.var(centred) ** 2) / n_paths)
    assert np.var(centred) == pytest.approx(variance, abs=4 * error)
    steps = np.arange(n + 1)
    np.testing.assert_allclose(
        result.inventory_variance[20:], (2 * p * (1 - p) * steps)[20:], rtol=0.06
    )


def test_inventory_maker_has_much_lower_risk():
    results = compare_market_makers(PAPER, n_paths=4000, seed=1)
    smart, naive = results["inventory"], results["symmetric"]
    assert smart.average_spread == pytest.approx(naive.average_spread)
    assert smart.pnl_std < 0.6 * naive.pnl_std
    assert smart.final_inventory.var() < 0.25 * naive.final_inventory.var()
    # The price of safety is a slightly lower average profit, not a free lunch.
    assert 0.85 * naive.pnl_mean < smart.pnl_mean < naive.pnl_mean


def test_strategies_agree_when_risk_aversion_vanishes():
    results = compare_market_makers(replace(PAPER, gamma=1e-7), n_paths=200, seed=2)
    np.testing.assert_array_equal(
        results["inventory"].final_inventory, results["symmetric"].final_inventory
    )
    np.testing.assert_allclose(results["inventory"].pnl, results["symmetric"].pnl, atol=1e-3)


def test_more_risk_aversion_means_less_inventory():
    stds = [
        simulate_market_maker(
            replace(PAPER, gamma=g), n_paths=2000, rng=np.random.default_rng(3)
        ).final_inventory_std
        for g in (0.01, 0.1, 0.5)
    ]
    assert stds[0] > stds[1] > stds[2]


def test_inventory_limit_holds():
    free = simulate_market_maker(PAPER, "symmetric", 500, rng=np.random.default_rng(4))
    capped = simulate_market_maker(PAPER, "symmetric", 500, 3, rng=np.random.default_rng(4))
    assert free.max_abs_inventory.max() > 3
    assert capped.max_abs_inventory.max() == 3
    at_limit = capped.example["inventory"][:-1] == 3
    np.testing.assert_array_equal(np.isnan(capped.example["bid"][:-1]), at_limit)


def test_pnl_accounting_without_price_moves():
    """With a constant mid and constant quotes, each fill earns exactly h."""
    p = replace(PAPER, sigma=0.0, q0=5)
    result = simulate_market_maker(p, "symmetric", 50, rng=np.random.default_rng(5))
    np.testing.assert_allclose(result.pnl, result.n_fills * result.average_spread / 2, atol=1e-9)


def test_bad_input():
    with pytest.raises(ValueError):
        MarketMakingParams(gamma=0.0)
    with pytest.raises(ValueError, match="whole number"):
        MarketMakingParams(horizon=1.0, dt=0.6)
    with pytest.raises(ValueError, match="unknown strategy"):
        simulate_market_maker(strategy="magic")
    with pytest.raises(ValueError):
        simulate_market_maker(max_inventory=0)
