from itertools import pairwise

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import approx_fprime

from mini_quant.microstructure import (
    HawkesParams,
    ZeroIntelligenceParams,
    fit_hawkes,
    hawkes_log_likelihood,
    hawkes_residuals,
    simulate_hawkes,
    simulate_zero_intelligence,
)
from mini_quant.microstructure.order_flow import _loglik_and_gradient

# ------------------------------------------------------- zero-intelligence flow


def test_order_count_without_market_orders_is_poisson():
    """Without market orders the number of resting orders is an M/M/infinity queue.

    Its stationary law is Poisson with mean (total limit rate) / cancel_rate.
    """
    p = ZeroIntelligenceParams(limit_rate=0.5, market_rate=0.0, cancel_rate=0.5, n_levels=10)
    # Samples 10 units apart have a correlation of exp(-0.5 * 10) < 1%.
    flow = simulate_zero_intelligence(p, 10_000, 10.0, rng=np.random.default_rng(1))
    n = flow.quotes["n_orders"].iloc[5:]
    expected = 2 * 0.5 * 10 / 0.5
    standard_error = np.sqrt(expected / len(n))
    assert n.mean() == pytest.approx(expected, abs=4 * standard_error)
    # Variance of a sample variance of a Poisson(m) law: about (2 m^2 + m) / n.
    assert n.var() == pytest.approx(
        expected, abs=4 * np.sqrt((2 * expected**2 + expected) / len(n))
    )


def test_flow_balance_and_invariants():
    p = ZeroIntelligenceParams(limit_rate=1.0, market_rate=2.0, cancel_rate=0.2, n_levels=10)
    horizon = 2000
    flow = simulate_zero_intelligence(p, horizon, 1.0, rng=np.random.default_rng(2))
    q = flow.quotes
    # Exact bookkeeping: what came in is still there, was traded, or was cancelled.
    assert flow.n_limit == len(flow.trades) + flow.n_cancel + len(flow.book)
    # Event counts are Poisson with known means.
    for count, rate in ((flow.n_limit, 20.0), (flow.n_market, 4.0)):
        assert count == pytest.approx(rate * horizon, abs=4 * np.sqrt(rate * horizon))
    # Stationary balance: limit rate = market rate + cancel_rate * E[orders].
    # The variance of a birth-death count is below its mean here, and its
    # correlation time is 1 / cancel_rate = 5, hence the standard error.
    expected = (20.0 - 4.0) / 0.2
    error = np.sqrt(expected * 2 * 5 / horizon)
    assert q["n_orders"].iloc[50:].mean() == pytest.approx(expected, abs=4 * error)
    valid = q.dropna()
    assert (valid["spread"] >= 1).all()
    assert valid["microprice"].between(valid["best_bid"], valid["best_ask"]).all()


def test_more_market_orders_widen_the_spread():
    spreads = [
        simulate_zero_intelligence(
            ZeroIntelligenceParams(market_rate=m), 1000, rng=np.random.default_rng(3)
        )
        .quotes["spread"][50:]
        .mean()
        for m in (0.5, 4.0)
    ]
    assert spreads[1] > 1.3 * spreads[0]


def test_decay_level_rates():
    p = ZeroIntelligenceParams(limit_rate=2.0, n_levels=3, decay=1.0)
    np.testing.assert_allclose(p.level_rates, [2.0, 1.0, 2 / 3])


# -------------------------------------------------------------- Hawkes process

PARAMS = HawkesParams(mu=0.5, alpha=1.2, beta=2.0)


def brute_force_loglik(p, t, horizon):
    """The definition, in O(n^2), with a numerical integral of the intensity."""
    lags = t[:, None] - t[None, :]
    kernel = np.where(lags > 0, np.exp(-p.beta * np.maximum(lags, 0)), 0.0)
    log_term = np.log(p.mu + p.alpha * kernel.sum(axis=1)).sum()
    # Midpoint rule between events, where the intensity is smooth.
    integral = 0.0
    edges = np.concatenate(([0.0], t, [horizon]))
    for left, right in pairwise(edges):
        width = (right - left) / 400
        x = left + width * (np.arange(400) + 0.5)
        past = t[t <= left]
        integral += width * np.sum(p.mu + p.alpha * np.exp(-p.beta * (x[:, None] - past)).sum(1))
    return log_term - integral


def test_loglik_matches_definition():
    t = simulate_hawkes(PARAMS, 40.0, np.random.default_rng(0))
    assert len(t) > 20
    assert hawkes_log_likelihood(PARAMS, t, 40.0) == pytest.approx(
        brute_force_loglik(PARAMS, t, 40.0), abs=1e-3
    )


def test_gradient_matches_finite_differences():
    t = simulate_hawkes(PARAMS, 100.0, np.random.default_rng(1))
    x = np.array([0.7, 0.9, 1.7])
    numeric = approx_fprime(x, lambda v: _loglik_and_gradient(*v, t, 100.0)[0], 1e-6)
    np.testing.assert_allclose(_loglik_and_gradient(*x, t, 100.0)[1], numeric, rtol=1e-3)


def test_mean_count_matches_theory():
    # Short horizon on purpose: the start-up effect is visible, so this tests the
    # transient formula and not only the long-run mean.
    rng = np.random.default_rng(2)
    counts = np.array([len(simulate_hawkes(PARAMS, 5.0, rng)) for _ in range(4000)])
    error = counts.std() / np.sqrt(len(counts))
    expected = PARAMS.expected_count(5.0)
    assert counts.mean() == pytest.approx(expected, abs=4 * error)
    assert PARAMS.mean_intensity * 5.0 - expected > 10 * error


def test_long_run_rate_and_dispersion():
    """Count variance / mean tends to 1 / (1 - n)^2 (Hawkes, 1971): 6.25 here, 1 for Poisson."""
    assert PARAMS.branching_ratio == pytest.approx(0.6)
    assert PARAMS.mean_intensity == pytest.approx(1.25)
    t = simulate_hawkes(PARAMS, 40_000.0, np.random.default_rng(3))
    counts = np.histogram(t, bins=np.arange(0, 40_001, 50))[0]
    m = len(counts)
    assert len(t) / 40_000 == pytest.approx(1.25, abs=4 * np.sqrt(1.25 * 6.25 / 40_000))
    # Finite windows of length w lower the ratio by (1 - (1 - n)^2) / (1 - n)^2 / (r w),
    # with r = beta - alpha (integral of the exponential autocovariance).
    expected = 6.25 - (6.25 - 1) / (0.8 * 50)
    assert counts.var() / counts.mean() == pytest.approx(expected, rel=4 * np.sqrt(2 / m))


def test_fit_recovers_parameters():
    horizon = 8000.0
    t = simulate_hawkes(PARAMS, horizon, np.random.default_rng(4))
    fit = fit_hawkes(t, horizon)
    assert fit.converged and fit.n_events == len(t)
    # The maximum must be at least as likely as the truth, and by Wilks' theorem
    # twice the gap follows a chi-square with 3 degrees of freedom.
    gap = 2 * (fit.log_likelihood - hawkes_log_likelihood(PARAMS, t, horizon))
    assert 0 <= gap < stats.chi2.ppf(0.999, df=3)
    assert fit.params.mu == pytest.approx(0.5, rel=0.1)
    assert fit.params.branching_ratio == pytest.approx(0.6, abs=0.04)
    assert fit.params.beta == pytest.approx(2.0, rel=0.12)


def test_fit_beats_poisson_only_on_clustered_data():
    """Likelihood ratio against a constant rate, whose best log-likelihood is n ln(n/T) - n.

    The estimated branching ratio is not tested on Poisson data: beta is then not
    identified and the estimate is noisy (above 0.1 in more than 10% of samples).
    What must hold is that the extra parameters bring no significant improvement.
    """

    def ratio(t, horizon):
        poisson = len(t) * np.log(len(t) / horizon) - len(t)
        return 2 * (fit_hawkes(t, horizon).log_likelihood - poisson)

    uniform = np.sort(np.random.default_rng(5).uniform(0, 2000, size=4000))
    # Poisson is the limit n -> 0 of the model, so the ratio cannot be negative
    # (up to the lower bound 1e-6 that the search puts on n).
    assert -0.01 < ratio(uniform, 2000) < stats.chi2.ppf(0.999, df=2)
    clustered = simulate_hawkes(PARAMS, 2000.0, np.random.default_rng(5))
    assert ratio(clustered, 2000) > 100


def test_residuals_are_unit_exponential_only_under_the_right_model():
    t = simulate_hawkes(PARAMS, 3000.0, np.random.default_rng(6))
    good = hawkes_residuals(PARAMS, t)
    assert stats.kstest(good, "expon").pvalue > 0.01
    assert abs(np.corrcoef(good[1:], good[:-1])[0, 1]) < 4 / np.sqrt(len(good))
    poisson = hawkes_residuals(HawkesParams(PARAMS.mean_intensity, 0.0, 1.0), t)
    assert stats.kstest(poisson, "expon").pvalue < 1e-6


def test_bad_input():
    with pytest.raises(ValueError, match="alpha < beta"):
        HawkesParams(1.0, 2.0, 2.0)
    with pytest.raises(ValueError, match="sorted"):
        hawkes_log_likelihood(PARAMS, np.array([2.0, 1.0]), 3.0)
    with pytest.raises(ValueError, match="at least 10"):
        fit_hawkes(np.array([1.0]), 3.0)
    with pytest.raises(ValueError):
        ZeroIntelligenceParams(cancel_rate=0.0)
    with pytest.raises(ValueError):
        simulate_zero_intelligence(horizon=1.0, sample_interval=2.0)
