import numpy as np
import pytest
from scipy import stats

from mini_quant.microstructure import (
    ZeroIntelligenceParams,
    autocorrelation,
    hill_tail_index,
    kurtosis_by_horizon,
    signature_plot,
    simulate_zero_intelligence,
    spread_distribution,
    stylized_facts,
)


def test_autocorrelation_of_ar1():
    n, phi = 100_000, 0.6
    noise = np.random.default_rng(0).standard_normal(n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + noise[i]
    acf = autocorrelation(x, 5)
    # Bartlett: the standard error is at most sqrt((1 + phi^2) / (1 - phi^2) / n).
    error = np.sqrt((1 + phi**2) / (1 - phi**2) / n)
    np.testing.assert_allclose(acf, phi ** np.arange(1, 6), atol=4 * error)


def test_kurtosis_of_independent_sums_falls_as_one_over_h():
    # An exponential variable has an excess kurtosis of 6, a sum of h of them 6 / h.
    x = np.random.default_rng(1).exponential(size=1_000_000)
    k = kurtosis_by_horizon(x, (1, 4, 10))
    np.testing.assert_allclose(k * k.index, 6.0, rtol=0.1)
    assert kurtosis_by_horizon(x[:5000], (1,))[1] == pytest.approx(stats.kurtosis(x[:5000]))


@pytest.mark.parametrize("a", [2.0, 3.0])
def test_hill_on_exact_pareto(a):
    n, fraction = 50_000, 0.05
    u = np.random.default_rng(2).random(n)
    signs = np.random.default_rng(3).choice((-1, 1), n)
    x = signs * (1 - u) ** (-1 / a)
    error = 1 / np.sqrt(n * fraction)
    assert hill_tail_index(x, fraction) == pytest.approx(a, rel=4 * error)
    assert hill_tail_index(100 * x, fraction) == pytest.approx(hill_tail_index(x, fraction))


def test_signature_plot_random_walk_and_bid_ask_bounce():
    rng = np.random.default_rng(4)
    n, half_spread = 200_000, 1.5
    walk = np.cumsum(rng.standard_normal(n))
    intervals = np.array([1, 2, 5, 20])
    np.testing.assert_allclose(signature_plot(walk, intervals), 1.0, rtol=0.03)
    # Roll (1984): trades at mid +/- h add 2 h^2 to the variance of any difference.
    observed = walk + half_spread * rng.choice((-1.0, 1.0), n)
    expected = np.sqrt(1.0 + 2 * half_spread**2 / intervals)
    np.testing.assert_allclose(signature_plot(observed, intervals), expected, rtol=0.03)


def test_book_simulation_shows_a_decreasing_signature():
    flow = simulate_zero_intelligence(
        ZeroIntelligenceParams(), 3000, 0.5, rng=np.random.default_rng(5)
    )
    prices = flow.trades["price"].iloc[200:].to_numpy(dtype=float)
    signature = signature_plot(prices, (1, 5, 50))
    assert signature[1] > signature[5] > signature[50]


def test_spread_distribution():
    d = spread_distribution(np.array([1, 1, 2, np.nan, 4]))
    assert d.to_dict() == {1.0: 0.5, 2.0: 0.25, 4.0: 0.25}


def test_summary_separates_gaussian_from_clustered_returns():
    rng = np.random.default_rng(6)
    n = 40_000
    gaussian = stylized_facts(rng.standard_normal(n))
    log_vol = np.zeros(n)
    shocks = rng.standard_normal(n) * 0.1
    for i in range(1, n):
        log_vol[i] = 0.98 * log_vol[i - 1] + shocks[i]
    clustered = stylized_facts(np.exp(log_vol) * rng.standard_normal(n))
    noise = 4 / np.sqrt(n)
    assert abs(gaussian.acf_abs_returns[1]) < noise and abs(gaussian.excess_kurtosis[1]) < 0.1
    assert clustered.acf_abs_returns[20] > 5 * noise
    assert clustered.excess_kurtosis[1] > 1
    assert clustered.tail_index < gaussian.tail_index


def test_bad_input():
    with pytest.raises(ValueError, match="at least"):
        autocorrelation(np.ones(3), 5)
    with pytest.raises(ValueError):
        hill_tail_index(np.zeros(100))
    with pytest.raises(ValueError):
        kurtosis_by_horizon(np.ones(100), (0,))
    with pytest.raises(ValueError):
        signature_plot(np.ones(10), (20,))
    assert autocorrelation(np.ones(50), 3).isna().all()
