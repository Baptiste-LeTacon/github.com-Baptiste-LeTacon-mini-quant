import math

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from mini_quant.metrics import sharpe_ratio
from mini_quant.validation import (
    SharpeMoments,
    deflate_best_trial,
    deflated_sharpe_ratio,
    effective_number_of_trials,
    expected_max_sharpe,
    minimum_track_record_length,
    per_period_sharpe,
    probabilistic_sharpe_ratio,
    sharpe_moments,
    sharpe_standard_error,
    smallest_detectable_sharpe,
)


def test_moments_agree_with_metrics_and_use_raw_kurtosis():
    r = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 100_000))
    m = sharpe_moments(r)
    assert m.sharpe_per_period * np.sqrt(252) == pytest.approx(sharpe_ratio(r))
    assert m.kurtosis_raw == pytest.approx(3.0, abs=0.06)  # 0 would mean excess kurtosis


# ------------------------------------------------------------- standard error


def test_standard_error_is_lo_2002_for_normal_returns():
    m = SharpeMoments(n_obs=1001, sharpe_per_period=0.5)
    assert sharpe_standard_error(m) == pytest.approx(math.sqrt((1 + 0.5**2 / 2) / 1000))


@pytest.mark.parametrize("sign", [1, -1])
def test_standard_error_matches_simulation_with_skewed_fat_tails(sign):
    # Exponential noise has skew 2 and raw kurtosis 9. The Sharpe is large on purpose,
    # so that the skew and kurtosis terms matter: normal theory gives 1.06 / sqrt(n),
    # against sqrt(1 -/+ 0.7 + 0.245) / sqrt(n) here.
    rng = np.random.default_rng(1)
    n, sr = 1000, 0.35
    x = sr + sign * (rng.exponential(size=(8000, n)) - 1.0)
    simulated = (x.mean(axis=1) / x.std(axis=1, ddof=1)).std()
    m = SharpeMoments(n, sr, skew=2.0 * sign, kurtosis_raw=9.0)
    assert sharpe_standard_error(m) == pytest.approx(simulated, rel=0.03)


# ------------------------------------------------- PSR and track record length


def test_psr_is_calibrated_when_the_true_sharpe_equals_the_benchmark():
    # Then the PSR is a uniform variable: below 0.05 / 0.5 / 0.95 with those frequencies.
    rng = np.random.default_rng(2)
    x = rng.normal(0.1, 1.0, size=(2000, 250))
    psr = np.array([probabilistic_sharpe_ratio(row, 0.1) for row in x])
    for level in (0.05, 0.5, 0.95):
        four_sigma = 4 * math.sqrt(level * (1 - level) / len(x))
        assert np.mean(psr < level) == pytest.approx(level, abs=four_sigma)


def test_min_track_record_published_example():
    # Bailey & Lopez de Prado (2012): annual Sharpe 2 against 1, daily, 95% -> 2.73 years.
    m = SharpeMoments(n_obs=500, sharpe_per_period=per_period_sharpe(2.0))
    days = minimum_track_record_length(m, per_period_sharpe(1.0), confidence=0.95)
    assert days / 252 == pytest.approx(2.73, abs=0.005)


def test_min_track_record_is_the_length_at_which_psr_reaches_the_confidence():
    m = SharpeMoments(500, 0.08, skew=-1.0, kurtosis_raw=7.0)
    n = minimum_track_record_length(m, 0.02, confidence=0.9)
    assert probabilistic_sharpe_ratio(
        SharpeMoments(round(n), 0.08, -1.0, 7.0), 0.02
    ) == pytest.approx(0.9, abs=1e-3)
    assert minimum_track_record_length(m, 0.08) == math.inf


# ----------------------------------------------------------- expected maximum


@pytest.mark.parametrize(
    "n, error", [(3, 0.03), (6, 0.03), (10, 0.025), (100, 0.01), (1000, 0.005)]
)
def test_expected_max_matches_exact_integral(n, error):
    # Exact: E[max] = integral of z * n * phi(z) * Phi(z)**(n - 1).
    exact, _ = integrate.quad(
        lambda z: z * n * stats.norm.pdf(z) * stats.norm.cdf(z) ** (n - 1), -10, 10, limit=200
    )
    # The published formula is asymptotic: its error peaks at 2.6% near n = 6, then fades.
    assert expected_max_sharpe(n, 1.0) == pytest.approx(exact, rel=error)
    assert expected_max_sharpe(n, 0.04) == pytest.approx(0.2 * expected_max_sharpe(n, 1.0))


def test_expected_max_of_one_trial_is_zero_and_never_negative():
    assert expected_max_sharpe(1, 1.0) == 0.0
    values = [expected_max_sharpe(n, 1.0) for n in np.linspace(1, 5, 50)]
    assert min(values) >= 0 and np.all(np.diff(values) >= 0)


# --------------------------------------------------------------- deflated Sharpe


def test_deflated_sharpe_published_example():
    # Bailey & Lopez de Prado (2014): annual Sharpe 2.5 over 1250 days (250 a year),
    # 100 trials with annual variance 1/2, skew -3, kurtosis 10.
    # Paper: bar = 0.1132 per day, DSR = 0.9004; 0.9505 if there had been 46 trials.
    m = SharpeMoments(1250, per_period_sharpe(2.5, 250), skew=-3.0, kurtosis_raw=10.0)
    v = 0.5 / 250
    assert expected_max_sharpe(100, v) == pytest.approx(0.1132, abs=5e-5)
    assert deflated_sharpe_ratio(m, 100, v) == pytest.approx(0.9004, abs=5e-5)
    assert deflated_sharpe_ratio(m, 46, v) == pytest.approx(0.9505, abs=5e-5)


def test_best_of_noise_fools_the_naive_test_but_not_the_deflated_one():
    rng = np.random.default_rng(3)
    results = [deflate_best_trial(rng.normal(size=(400, 40))) for _ in range(400)]
    psr = np.array([r.psr for r in results])
    dsr = np.array([r.dsr for r in results])
    # The naive test fires as soon as one of 40 trials is lucky: 1 - 0.95**40 = 87%.
    assert np.mean(psr > 0.95) == pytest.approx(1 - 0.95**40, abs=4 * math.sqrt(0.87 * 0.13 / 400))
    assert np.mean(dsr > 0.95) < 0.02
    # The bar is where the winner of a noise contest lands, so the DSR centers on 0.5.
    assert np.median(dsr) == pytest.approx(0.5, abs=0.06)


def test_real_skill_survives_deflation():
    rng = np.random.default_rng(4)
    x = pd.DataFrame(rng.normal(size=(2000, 40))).rename(columns=str)
    x["7"] += 0.15  # daily Sharpe 0.15, i.e. 2.4 a year
    r = deflate_best_trial(x)
    assert r.best_trial == "7"
    assert r.dsr > 0.95
    assert r.dsr < r.psr  # deflation always costs something


def test_single_trial_needs_no_deflation():
    r = deflate_best_trial(np.random.default_rng(5).normal(0.05, 1, size=(500, 1)))
    assert r.n_trials == 1 and r.dsr == r.psr


# ----------------------------------------------------- effective number of trials


def test_effective_trials_of_duplicates_is_the_number_of_groups():
    base = np.random.default_rng(6).normal(size=(5000, 4))
    copies = np.repeat(base, 10, axis=1) * np.arange(1, 41)  # leverage changes nothing
    # The 4 groups are only nearly uncorrelated in a finite sample.
    assert effective_number_of_trials(copies) == pytest.approx(4, abs=0.1)
    assert effective_number_of_trials(copies[:, :10]) == pytest.approx(1)


def test_effective_trials_with_equal_correlation_is_the_published_interpolation():
    # Build a sample whose correlations are EXACTLY rho, by whitening random data.
    rho, n = 0.6, 20
    z = np.random.default_rng(7).normal(size=(500, n))
    z -= z.mean(axis=0)
    white = z @ np.linalg.inv(np.linalg.cholesky(z.T @ z)).T
    corr = np.full((n, n), rho) + (1 - rho) * np.eye(n)
    x = white @ np.linalg.cholesky(corr).T
    assert effective_number_of_trials(x) == pytest.approx(rho + (1 - rho) * n)
    assert effective_number_of_trials(white) == pytest.approx(n)


# ------------------------------------------------------------------- bad input


def test_excess_kurtosis_is_caught():
    with pytest.raises(ValueError, match="excess"):
        SharpeMoments(100, 0.1, kurtosis_raw=0.0)


def test_bad_inputs():
    with pytest.raises(ValueError):
        sharpe_moments(np.ones(10))
    with pytest.raises(ValueError):
        expected_max_sharpe(0.5, 1.0)
    with pytest.raises(ValueError):
        expected_max_sharpe(10, -1.0)
    with pytest.raises(ValueError):
        deflate_best_trial(np.array([[0.1, np.nan], [0.2, 0.1], [0.3, 0.2]]))
    with pytest.raises(ValueError):
        deflate_best_trial(np.array([[0.1], [0.2], [0.0]]), n_trials=10)


# ------------------------------------------------------ smallest detectable Sharpe


def test_detectable_sharpe_of_one_trial_is_the_critical_value():
    assert smallest_detectable_sharpe(2500) == pytest.approx(1.6448536 / 50)


def test_detectable_sharpe_is_found_as_often_as_promised():
    # 50 strategies, one with skill: Bonferroni must find it 80% of the time.
    n, trials, runs = 400, 50, 4000
    true = smallest_detectable_sharpe(n, trials, power=0.8)
    x = np.random.default_rng(0).normal(true, 1.0, size=(runs, n))
    t = x.mean(axis=1) / x.std(axis=1, ddof=1) * np.sqrt(n)
    assert (t > stats.norm.isf(0.05 / trials)).mean() == pytest.approx(0.8, abs=0.03)


def test_detectable_sharpe_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        smallest_detectable_sharpe(100, 0)
    with pytest.raises(ValueError):
        smallest_detectable_sharpe(100, power=1.0)
