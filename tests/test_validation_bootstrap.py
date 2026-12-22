import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mini_quant.metrics import sharpe_ratio
from mini_quant.validation import (
    bootstrap_ci,
    optimal_block_length,
    reality_check,
    spa_test,
    stationary_bootstrap_indices,
)
from mini_quant.validation.bootstrap import _long_run_variance


def ar1(rho: float, n: int, n_series: int, rng: np.random.Generator) -> np.ndarray:
    """Independent AR(1) columns with mean 0; the first 100 values are burnt in."""
    noise = rng.normal(size=(n + 100, n_series))
    x = np.zeros_like(noise)
    for t in range(1, len(x)):
        x[t] = rho * x[t - 1] + noise[t]
    return x[100:]


# ------------------------------------------------------------------- resampling


def test_indices_have_geometric_blocks_and_cover_all_dates_evenly():
    n, block, n_boot = 200, 8.0, 5000
    idx = stationary_bootstrap_indices(n, block, n_boot, rng=0)
    assert idx.shape == (n_boot, n) and idx.min() == 0 and idx.max() == n - 1
    # A step other than +1 (mod n) is a jump. A jump lands on the next date by chance
    # with probability 1/n, hence the small factor.
    jumps = (np.diff(idx, axis=1) % n) != 1
    p = 1 / block * (1 - 1 / n)
    assert jumps.mean() == pytest.approx(p, abs=4 * np.sqrt(p / jumps.size))
    # Geometric lengths have no memory: a jump is as likely right after another jump.
    after_jump = jumps[:, 1:][jumps[:, :-1]]
    assert after_jump.mean() == pytest.approx(p, abs=4 * np.sqrt(p / after_jump.size))
    # Stationarity: every date is drawn equally often (wrapping around makes it so).
    share = np.bincount(idx.ravel(), minlength=n) / idx.size
    np.testing.assert_allclose(share, 1 / n, rtol=0.15)


def test_same_seed_same_draws():
    a, b = (stationary_bootstrap_indices(50, 5, 10, rng=1) for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_long_run_variance_formula_matches_brute_force_resampling():
    x = ar1(0.5, 60, 2, np.random.default_rng(2))
    idx = stationary_bootstrap_indices(60, 6.0, 40_000, rng=3)
    simulated = 60 * x[idx].mean(axis=1).var(axis=0)
    # The relative error of a variance over B draws is sqrt(2 / B) = 0.7%.
    np.testing.assert_allclose(_long_run_variance(x, 6.0), simulated, rtol=0.03)
    # Blocks of one day: only the plain variance is left.
    np.testing.assert_allclose(_long_run_variance(x, 1.0), x.var(axis=0))


# ----------------------------------------------------------------- block length


@pytest.mark.parametrize("rho", [0.3, 0.6])
def test_block_length_matches_ar1_theory(rho):
    # For an AR(1), G / g = 2 * rho / (1 - rho**2), so the optimum is known exactly.
    n = 20_000
    theory = (2 * rho / (1 - rho**2)) ** (2 / 3) * n ** (1 / 3)
    x = ar1(rho, n, 40, np.random.default_rng(4))
    # The estimator converges slowly; its median must be within 10% at this size.
    assert np.median([optimal_block_length(c) for c in x.T]) == pytest.approx(theory, rel=0.10)


def test_block_length_of_independent_data_is_one():
    x = np.random.default_rng(5).normal(size=(1000, 50))
    assert np.median([optimal_block_length(c) for c in x.T]) == 1.0


def test_block_length_stays_in_bounds_on_a_trend():
    assert 1.0 <= optimal_block_length(np.arange(300.0)) <= 3 * np.sqrt(300)


# --------------------------------------------------------- confidence intervals


def test_coverage_on_ar1_needs_blocks():
    rng = np.random.default_rng(6)
    x = ar1(0.5, 500, 400, rng)
    hits = {None: 0, 1.0: 0}
    for column in x.T:
        for block in hits:
            ci = bootstrap_ci(column, np.mean, 0.90, n_boot=200, block_length=block, rng=rng)
            hits[block] += ci.lower <= 0.0 <= ci.upper

    def theoretical_coverage(block: float) -> float:
        # Cutting blocks loses part of the memory, so even a perfect block bootstrap
        # misses the nominal 90%. For an AR(1), R(k) = rho**k / (1 - rho**2) and the
        # variance seen by the bootstrap is about sum_k (1 - 1/block)**|k| * R(k), less
        # the usual bias from estimating the mean (long-run variance * 2 * block / n).
        r = 0.5 * (1 - 1 / block)
        long_run = 1 / (1 - 0.5) ** 2
        seen = (1 + 2 * r / (1 - r)) / (1 - 0.5**2) - long_run * 2 * block / 500
        return 2 * stats.norm.cdf(1.645 * np.sqrt(seen / long_run)) - 1

    blocks_theory = theoretical_coverage(8.0)  # 8 = average automatic length here
    single_days_theory = theoretical_coverage(1.0)
    assert blocks_theory == pytest.approx(0.86, abs=0.01)
    assert single_days_theory == pytest.approx(0.66, abs=0.01)
    for block, theory in ((None, blocks_theory), (1.0, single_days_theory)):
        four_se = 4 * np.sqrt(theory * (1 - theory) / 400)
        assert hits[block] / 400 == pytest.approx(theory, abs=four_se)


def test_standard_error_of_an_independent_mean():
    x = np.random.default_rng(7).normal(size=400)
    ci = bootstrap_ci(x, np.mean, n_boot=5000, block_length=1, rng=0)
    assert ci.standard_error == pytest.approx(x.std() / 20, rel=0.04)
    assert ci.lower < ci.estimate < ci.upper


def test_basic_interval_mirrors_the_percentile_one():
    x = np.random.default_rng(8).exponential(size=100)
    a = bootstrap_ci(x, np.var, rng=1, n_boot=300)
    b = bootstrap_ci(x, np.var, rng=1, n_boot=300, method="basic")
    assert b.lower == pytest.approx(2 * a.estimate - a.upper)
    assert b.upper == pytest.approx(2 * a.estimate - a.lower)


def test_table_rows_stay_together_and_metrics_are_accepted():
    x = pd.Series(np.random.default_rng(9).normal(0.001, 0.01, 300))
    assert np.isfinite(bootstrap_ci(x, sharpe_ratio, n_boot=50, rng=0).upper)
    # The second column is the first plus 1: true on every resample only if rows are kept.
    table = pd.DataFrame({"a": x, "b": x + 1})
    ci = bootstrap_ci(table, lambda d: (d[:, 1] - d[:, 0]).mean(), n_boot=50, rng=0)
    np.testing.assert_allclose(ci.samples, 1.0)


# ------------------------------------------------------- Reality Check and SPA


def test_size_is_near_nominal_when_all_strategies_equal_the_benchmark():
    rng = np.random.default_rng(10)
    n_sim, rejections = 500, np.zeros(2)
    for _ in range(n_sim):
        x = rng.normal(size=(250, 8))
        rejections += (
            spa_test(x, n_boot=199, block_length=2, rng=rng).p_value <= 0.10,
            reality_check(x, n_boot=199, block_length=2, rng=rng).p_value <= 0.10,
        )
    # 4 standard errors = 0.054 around 10%. Testing the best of 8 naively would
    # reject 1 - 0.9**8 = 57% of the time.
    np.testing.assert_allclose(rejections / n_sim, 0.10, atol=0.054)


def test_one_good_strategy_is_found():
    x = pd.DataFrame(np.random.default_rng(11).normal(size=(500, 10))).add_prefix("s")
    x["s4"] += 0.25  # t-statistic around 5.6
    for result in (spa_test(x, rng=0), reality_check(x, rng=0)):
        assert result.p_value < 0.01
        assert result.best_strategy == "s4"


def test_bad_strategies_weaken_the_reality_check_but_not_spa():
    # The point of Hansen (2005): volatile losers inflate White's null distribution.
    rng = np.random.default_rng(12)
    good = rng.normal(0.2, 1.0, size=(500, 1))
    losers = rng.normal(-3.0, 10.0, size=(500, 30))
    x = np.hstack([good, losers])
    assert spa_test(x, block_length=1, rng=0).p_value < 0.01
    assert reality_check(x, block_length=1, rng=0).p_value > 0.5


def test_spa_p_values_are_ordered():
    rng = np.random.default_rng(13)
    for _ in range(20):
        x = rng.normal(rng.normal(0, 0.1, size=12), 1.0, size=(200, 12))
        r = spa_test(x, n_boot=200, rng=rng)
        assert r.p_value_lower <= r.p_value <= r.p_value_upper


def test_no_strategy_above_the_benchmark_gives_p_value_one():
    x = np.random.default_rng(14).normal(-1.0, 1.0, size=(100, 3))
    r = spa_test(x, n_boot=100, rng=0)
    assert r.statistic == 0.0 and r.p_value == 1.0


def test_benchmark_is_subtracted_date_by_date():
    rng = np.random.default_rng(15)
    market = pd.Series(rng.normal(0.1, 1.0, 400))
    x = pd.DataFrame(rng.normal(0.0, 0.1, size=(400, 3))).add(market, axis=0)
    assert spa_test(x, 0.0, block_length=1, rng=0).p_value == pytest.approx(
        spa_test(x.to_numpy(), np.zeros(400), block_length=1, rng=0).p_value
    )
    by_hand = spa_test(x.sub(market, axis=0), block_length=3, rng=0)
    assert spa_test(x, market, block_length=3, rng=0).statistic == pytest.approx(by_hand.statistic)


def test_bad_inputs():
    x = np.random.default_rng(16).normal(size=100)
    with pytest.raises(ValueError):
        stationary_bootstrap_indices(10, 0.5, 5)
    with pytest.raises(ValueError):
        bootstrap_ci(x, np.mean, confidence=95)
    with pytest.raises(ValueError):
        bootstrap_ci(x, np.mean, method="magic")
    with pytest.raises(ValueError):  # a strategy identical to its benchmark
        spa_test(np.column_stack([x, x + x**2]), x)
    with pytest.raises(ValueError, match="same dates"):
        spa_test(pd.DataFrame({"a": x}), pd.Series(x, index=range(1, 101)))
