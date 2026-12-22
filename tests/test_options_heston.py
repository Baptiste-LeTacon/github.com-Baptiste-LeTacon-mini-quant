from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from mini_quant.options import (
    HestonParams,
    black_price,
    calibrate_heston,
    heston_characteristic_function,
    heston_implied_vol,
    heston_mc_price,
    heston_price,
    simulate_heston,
)

F = 100.0
EQUITY = HestonParams(kappa=2.0, theta=0.05, xi=0.6, rho=-0.7, v0=0.03)
# Strong vol of vol: Feller is badly violated, as in most fits to index options.
STRESSED = HestonParams(kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)


def test_params_validation_and_feller():
    assert HestonParams(2, 0.04, 0.39, -0.5, 0.04).feller  # 0.16 >= 0.1521
    assert not STRESSED.feller
    with pytest.raises(ValueError):
        HestonParams(2, 0.04, 0.4, -1.0, 0.04)
    with pytest.raises(ValueError):
        HestonParams(-2, 0.04, 0.4, 0.0, 0.04)


def test_characteristic_function_martingale():
    # phi(0) = 1 (probabilities sum to one) and phi(-i) = E[S_T / F] = 1.
    for t in (0.01, 1.0, 30.0):
        phi = heston_characteristic_function([0.0, -1j], STRESSED, t)
        np.testing.assert_allclose(phi, 1.0, atol=1e-12)


def _cf_by_ode(u, p, maturity, steps=4000):
    """Solve the Riccati equations of the model by Runge-Kutta, without any logarithm."""

    def slope(d):
        return (
            -0.5 * (u * u + 1j * u) + (p.rho * p.xi * 1j * u - p.kappa) * d + 0.5 * p.xi**2 * d * d
        )

    h, c, d = maturity / steps, 0j, 0j
    for _ in range(steps):
        k1 = slope(d)
        k2 = slope(d + h * k1 / 2)
        k3 = slope(d + h * k2 / 2)
        k4 = slope(d + h * k3)
        # C' = kappa * theta * D, integrated with the matching Simpson weights.
        c += p.kappa * p.theta * h * (d + h * (k1 + k2 + k3) / 6)
        d += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return np.exp(c + d * p.v0)


@pytest.mark.parametrize("maturity", [0.1, 2.0, 15.0])
def test_characteristic_function_solves_the_riccati_equations(maturity):
    # 15 years is where the original Heston formula picks the wrong branch of the log.
    for u in (0.5, 3.0, 8.0):
        phi = heston_characteristic_function(u, EQUITY, maturity)
        assert abs(phi - _cf_by_ode(u, EQUITY, maturity)) < 1e-8


@pytest.mark.parametrize("params", [EQUITY, STRESSED])
@pytest.mark.parametrize("maturity", [0.02, 0.5, 5.0])
def test_price_matches_an_independent_inversion(params, maturity):
    # Gil-Pelaez: C = F * P1 - K * P2, two integrals with an adaptive integrator, instead
    # of our single control-variated integral on fixed nodes.
    strikes = F * np.exp(np.array([-2.0, 0.0, 1.0]) * 0.2 * np.sqrt(maturity))
    edges = [1e-12, 1, 5, 20, 60, 200, 600, 2000, 6000]

    def probability(k, shift):
        def f(u):
            phi = heston_characteristic_function(u - 1j * shift, params, maturity)
            return (np.exp(-1j * u * np.log(k / F)) * phi / (1j * u)).real

        parts = [
            quad(f, a, b, limit=400, epsabs=1e-11, epsrel=1e-11)[0] for a, b in pairwise(edges)
        ]
        return 0.5 + sum(parts) / np.pi

    expected = [F * probability(k, 1) - k * probability(k, 0) for k in strikes]
    np.testing.assert_allclose(heston_price(params, F, strikes, maturity), expected, atol=1e-7)


def test_small_vol_of_vol_is_black_scholes():
    k = np.array([70.0, 100.0, 130.0])
    for t in (0.1, 1.0, 4.0):
        errors = []
        for xi in (1e-3, 1e-4, 1e-6):
            p = HestonParams(2.0, 0.05, xi, -0.7, 0.03)
            # Deterministic variance: Black-Scholes with the average variance.
            average = 0.05 + (0.03 - 0.05) * (1 - np.exp(-2.0 * t)) / (2.0 * t)
            exact = black_price(F, k, t, np.sqrt(average))
            errors.append(np.abs(heston_price(p, F, k, t) - exact).max())
        assert errors[2] < 1e-5
        assert errors[1] == pytest.approx(errors[0] / 10, rel=0.1)  # first order in xi


def test_parity_discount_and_shape_of_prices():
    k = np.linspace(20, 300, 141)
    call = heston_price(STRESSED, F, k, 1.0, 0.95)
    put = heston_price(STRESSED, F, k, 1.0, 0.95, "put")
    np.testing.assert_allclose(call - put, 0.95 * (F - k), atol=1e-10)
    assert (call > 0).all() and (np.diff(call) < 0).all()
    assert (np.diff(call, 2) > -1e-9).all()  # convex in K: no butterfly arbitrage


def test_rho_sets_the_sign_of_the_skew():
    k = [85.0, 115.0]
    down = heston_implied_vol(HestonParams(2, 0.04, 0.5, -0.7, 0.04), F, k, 0.5)
    up = heston_implied_vol(HestonParams(2, 0.04, 0.5, 0.7, 0.04), F, k, 0.5)
    flat = heston_implied_vol(HestonParams(2, 0.04, 0.5, 0.0, 0.04), F, [80, 125.0], 0.5)
    assert down[0] > down[1] + 0.03 and up[1] > up[0] + 0.03
    assert flat[0] == pytest.approx(flat[1], abs=1e-9)  # symmetric smile in ln(K / F)


# ---------------------------------------------------------------- simulation


def test_simulated_moments():
    s, v = simulate_heston(
        STRESSED, F, 1.0, 0.03, 0.01, n_steps=20, n_paths=40_000, rng=np.random.default_rng(0)
    )
    assert s.shape == v.shape == (21, 40_000)
    assert (v >= 0).all() and (v == 0).any()  # Feller violated: zero is reached

    def z_score(sample, mean):
        return (sample.mean() - mean) / (sample.std() / np.sqrt(sample.size))

    assert abs(z_score(s[-1], F * np.exp(0.02))) < 4
    # CIR variance: known mean and variance at any date.
    kappa, theta, xi, v0 = STRESSED.kappa, STRESSED.theta, STRESSED.xi, STRESSED.v0
    e = np.exp(-kappa)
    mean = theta + (v0 - theta) * e
    var = v0 * xi**2 * e * (1 - e) / kappa + theta * xi**2 * (1 - e) ** 2 / (2 * kappa)
    assert abs(z_score(v[-1], mean)) < 4
    assert abs(z_score((v[-1] - mean) ** 2, var)) < 4


@pytest.mark.parametrize("params", [EQUITY, STRESSED])
@pytest.mark.parametrize("strike", [80.0, 100.0, 115.0])
def test_semi_analytic_price_matches_monte_carlo(params, strike):
    mc = heston_mc_price(
        params, F, strike, 1.0, 0.97, n_steps=50, n_paths=40_000, rng=np.random.default_rng(1)
    )
    assert abs(mc.price - heston_price(params, F, strike, 1.0, 0.97)) < 4 * mc.std_error
    assert mc.std_error < 0.1


# ---------------------------------------------------------------- calibration


def _quotes(params):
    rows = [
        (k, t, F * np.exp(0.03 * t), np.exp(-0.04 * t))
        for t in (0.04, 0.1, 0.25, 0.5, 1.0, 2.0)
        for k in F * np.exp(np.linspace(-2.5, 1.5, 15) * 0.2 * np.sqrt(t))
    ]
    quotes = pd.DataFrame(rows, columns=["strike", "maturity", "forward", "discount"])
    quotes["iv"] = heston_implied_vol(params, quotes.forward, quotes.strike, quotes.maturity)
    return quotes


@pytest.mark.parametrize("truth", [EQUITY, HestonParams(6.0, 0.04, 2.0, -0.75, 0.02)])
def test_calibration_recovers_known_parameters(truth):
    fit = calibrate_heston(_quotes(truth))
    for name in ("kappa", "theta", "xi", "rho", "v0"):
        assert getattr(fit.params, name) == pytest.approx(getattr(truth, name), rel=1e-4)
    assert fit.rmse < 1e-4 and fit.converged and fit.at_bounds == ()


def test_calibration_from_prices_equals_calibration_from_vols():
    quotes = _quotes(EQUITY)
    quotes["kind"] = np.where(quotes.strike > quotes.forward, "call", "put")
    quotes["price"] = heston_price(
        EQUITY, quotes.forward, quotes.strike, quotes.maturity, quotes.discount, quotes.kind
    )
    fit = calibrate_heston(quotes.drop(columns="iv"))
    assert fit.params.kappa == pytest.approx(EQUITY.kappa, rel=1e-4)
    np.testing.assert_allclose(fit.fitted["market_iv"], quotes["iv"], atol=1e-8)


def test_calibration_with_noise_reaches_the_noise_level():
    quotes = _quotes(EQUITY)
    noise = np.random.default_rng(2).normal(0, 0.003, len(quotes))
    quotes["iv"] += noise
    quotes.index = quotes.index[::-1]
    fit = calibrate_heston(quotes)
    # The optimum cannot be worse than the true parameters, whose error is the noise itself.
    assert 0.2 < fit.rmse <= 100 * np.sqrt(np.mean(noise**2))
    assert fit.params.rho == pytest.approx(EQUITY.rho, abs=0.05)
    assert fit.fitted.index.equals(quotes.index)
    assert fit.rmse == pytest.approx(np.sqrt((fit.fitted["error"] ** 2).mean()))


def test_calibration_reports_parameters_stuck_on_a_bound():
    fit = calibrate_heston(_quotes(EQUITY), bounds={"xi": (0.01, 0.3)})
    assert "xi" in fit.at_bounds


def test_calibration_rejects_bad_quotes():
    quotes = _quotes(EQUITY)
    with pytest.raises(ValueError, match="missing columns"):
        calibrate_heston(quotes.drop(columns="forward"))
    with pytest.raises(ValueError, match="'price'"):
        calibrate_heston(quotes.drop(columns="iv"))
    with pytest.raises(ValueError, match="at least 5"):
        calibrate_heston(quotes.head(3))
    quotes.loc[0, "iv"] = np.nan
    with pytest.raises(ValueError, match="implied vol"):
        calibrate_heston(quotes)
