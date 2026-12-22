import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mini_quant.risk import GarchParams, fit_garch, garch_variance, simulate_garch
from mini_quant.risk.garch import _log_likelihood

TRUE = GarchParams(mu=0.0005, omega=2e-6, alpha=0.08, beta=0.90)


@pytest.fixture(scope="module")
def long_fit():
    r, sigma = simulate_garch(TRUE, 20_000, np.random.default_rng(0))
    series = pd.Series(r, index=pd.date_range("1950-01-01", periods=len(r)))
    return series, sigma, fit_garch(series)


def test_variance_recursion_matches_a_plain_loop():
    r = np.random.default_rng(1).normal(0, 0.01, 50)
    expected = [TRUE.unconditional_variance]
    for value in r:
        shock = (value - TRUE.mu) ** 2
        expected.append(TRUE.omega + TRUE.alpha * shock + TRUE.beta * expected[-1])
    np.testing.assert_allclose(garch_variance(r, TRUE), expected, rtol=1e-12)


def test_gradient_matches_finite_differences():
    x = np.random.default_rng(2).normal(size=300)
    theta = np.array([0.05, 0.1, 0.12, 0.75])
    scores = _log_likelihood(theta, x, 1.0)[1].sum(axis=0)
    for i in range(4):
        h = 1e-6 * np.eye(4)[i]
        up, down = _log_likelihood(theta + h, x, 1.0)[0], _log_likelihood(theta - h, x, 1.0)[0]
        assert scores[i] == pytest.approx((up - down) / 2e-6, rel=1e-5)


def test_fit_recovers_the_true_parameters(long_fit):
    _, sigma, fit = long_fit
    truth = np.array([TRUE.mu, TRUE.omega, TRUE.alpha, TRUE.beta])
    p = fit.params
    estimate = np.array([p.mu, p.omega, p.alpha, p.beta])
    z = (estimate - truth) / fit.std_errors.to_numpy()
    assert (np.abs(z) < 3).all()
    assert p.alpha == pytest.approx(0.08, abs=0.015) and p.beta == pytest.approx(0.90, abs=0.02)
    np.testing.assert_allclose(fit.conditional_volatility.iloc[100:], sigma[100:], rtol=0.05)


def test_likelihood_at_the_estimate_is_the_sum_of_normal_densities(long_fit):
    r, _, fit = long_fit
    density = stats.norm.logpdf(r, fit.params.mu, fit.conditional_volatility)
    assert fit.log_likelihood == pytest.approx(density.sum(), rel=1e-9)
    # A maximum: at least as good as the true parameters.
    path = garch_variance(r, TRUE, initial_variance=float(r.var(ddof=0)))[:-1]
    assert fit.log_likelihood >= stats.norm.logpdf(r, TRUE.mu, np.sqrt(path)).sum()


def test_standardised_residuals_have_unit_variance_and_no_clusters(long_fit):
    r, _, fit = long_fit
    z = fit.standardized_residuals
    assert z.index.equals(r.index)
    assert z.std() == pytest.approx(1.0, abs=0.01)
    # Bound: 3 standard errors, 3 / sqrt(20000) = 0.021.
    assert abs((z**2).autocorr(1)) < 0.021 < (r**2).autocorr(1)


def test_standard_errors_match_the_spread_of_estimates():
    rng = np.random.default_rng(3)
    params = GarchParams(0.0, 0.05, 0.15, 0.80)
    fits = [fit_garch(simulate_garch(params, 4000, rng)[0]) for _ in range(60)]
    for name in ["mu", "alpha", "beta"]:
        spread = np.std([getattr(f.params, name) for f in fits], ddof=1)
        typical = np.median([f.std_errors[name] for f in fits])
        # The spread of 60 draws has itself a 9% standard error.
        assert typical == pytest.approx(spread, rel=0.3)


def test_rescaling_returns_rescales_the_fit():
    r, _ = simulate_garch(TRUE, 3000, np.random.default_rng(4))
    a, b = fit_garch(r), fit_garch(100 * r)
    assert b.params.mu == pytest.approx(100 * a.params.mu, rel=1e-4)
    assert b.params.omega == pytest.approx(1e4 * a.params.omega, rel=1e-4)
    assert b.params.alpha == pytest.approx(a.params.alpha, rel=1e-4)
    assert b.log_likelihood == pytest.approx(a.log_likelihood - 3000 * np.log(100), rel=1e-9)


def test_forecast_follows_the_recursion_and_converges(long_fit):
    fit = long_fit[2]
    f = fit.forecast(5000)
    p = fit.params
    assert f.loc[1] == pytest.approx(fit.next_variance)
    # E[sigma_{h+1}^2] = omega + (alpha + beta) E[sigma_h^2].
    np.testing.assert_allclose(f.iloc[1:], p.omega + p.persistence * f.iloc[:-1], rtol=1e-12)
    assert f.iloc[-1] == pytest.approx(p.unconditional_variance, rel=1e-6)


def test_simulation_moments():
    # Bollerslev (1986): kurtosis 3 (1 - (a+b)^2) / (1 - (a+b)^2 - 2 a^2).
    p = GarchParams(mu=0.1, omega=0.2, alpha=0.1, beta=0.7)
    r, sigma = simulate_garch(p, 300_000, np.random.default_rng(5))
    assert r.mean() == pytest.approx(0.1, abs=0.01)
    assert r.var() == pytest.approx(1.0, rel=0.02)
    kurtosis = 3 * (1 - 0.8**2) / (1 - 0.8**2 - 2 * 0.1**2)
    assert stats.kurtosis(r, fisher=False) == pytest.approx(kurtosis, rel=0.03)
    z = (r - 0.1) / sigma
    assert z.std() == pytest.approx(1.0, abs=0.01)


def test_simulation_is_reproducible_and_student_shocks_are_standardised():
    a, _ = simulate_garch(TRUE, 100, np.random.default_rng(6))
    b, _ = simulate_garch(TRUE, 100, np.random.default_rng(6))
    np.testing.assert_array_equal(a, b)
    r, sigma = simulate_garch(TRUE, 100_000, np.random.default_rng(7), degrees_of_freedom=8)
    z = (r - TRUE.mu) / sigma
    assert z.std() == pytest.approx(1.0, abs=0.015)
    assert stats.kurtosis(z) == pytest.approx(1.5, abs=0.4)  # 6 / (nu - 4)


def test_white_noise_has_no_garch_effect():
    r = np.random.default_rng(8).normal(0, 0.01, 5000)
    fit = fit_garch(r)
    assert fit.params.alpha < 0.02
    assert np.sqrt(fit.forecast(1).iloc[0]) == pytest.approx(0.01, rel=0.05)


def test_bad_inputs():
    with pytest.raises(ValueError, match="stationary"):
        GarchParams(0, 1e-6, 0.2, 0.8)
    with pytest.raises(ValueError, match="omega"):
        GarchParams(0, 0, 0.1, 0.8)
    with pytest.raises(ValueError, match="at least 50"):
        fit_garch(np.zeros(10))
    with pytest.raises(ValueError, match="constant"):
        fit_garch(np.full(100, 0.01))
    with pytest.raises(ValueError, match="missing"):
        fit_garch(np.r_[np.nan, np.random.default_rng(0).normal(size=99)])
    with pytest.raises(ValueError, match="degrees_of_freedom"):
        simulate_garch(TRUE, 10, degrees_of_freedom=2)
