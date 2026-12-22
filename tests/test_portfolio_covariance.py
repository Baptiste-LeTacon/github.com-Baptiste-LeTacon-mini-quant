import numpy as np
import pandas as pd
import pytest

from mini_quant.portfolio import (
    condition_number,
    denoise_covariance,
    ewma_covariance,
    ledoit_wolf,
    marchenko_pastur_bounds,
    sample_covariance,
)


def factor_model(n: int, rng: np.random.Generator) -> np.ndarray:
    """True covariance: one market factor plus independent noise."""
    beta = rng.uniform(0.5, 1.5, n)
    return 1e-4 * (np.outer(beta, beta) + np.diag(rng.uniform(0.5, 3.0, n)))


def test_sample_covariance_matches_numpy_and_keeps_labels():
    x = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 3)), columns=list("abc"))
    s = sample_covariance(x)
    np.testing.assert_allclose(s, np.cov(x.to_numpy().T), rtol=1e-12)
    assert list(s.index) == list(s.columns) == list("abc")


def test_ewma_two_days_by_hand():
    # Weights 1/3 (old) and 2/3 (recent) for a decay of 0.5.
    s = ewma_covariance(np.array([[1.0, 0.0], [2.0, 1.0]]), decay=0.5)
    np.testing.assert_allclose(s, [[1 / 3 + 8 / 3, 4 / 3], [4 / 3, 2 / 3]])


def test_ewma_without_decay_is_the_mean_outer_product():
    x = np.random.default_rng(1).normal(size=(30, 4))
    np.testing.assert_allclose(ewma_covariance(x, decay=1.0), x.T @ x / 30)


@pytest.mark.parametrize("target", ["constant_correlation", "identity"])
def test_ledoit_wolf_intensity_matches_the_paper_written_with_loops(target):
    rng = np.random.default_rng(2)
    t, n = 25, 4
    # Two unrelated pairs with unequal volatilities: neither target is the truth.
    corr = np.eye(n)
    corr[0, 1] = corr[1, 0] = 0.8
    corr[2, 3] = corr[3, 2] = 0.5
    vol = np.array([1.0, 2.0, 1.5, 0.7])
    x = rng.multivariate_normal(np.zeros(n), corr * np.outer(vol, vol), size=t)
    x = x - x.mean(axis=0)
    s = np.array([[np.mean(x[:, i] * x[:, j]) for j in range(n)] for i in range(n)])
    noise = [[x[:, i] * x[:, j] - s[i, j] for j in range(n)] for i in range(n)]
    pi = sum(np.mean(noise[i][j] ** 2) for i in range(n) for j in range(n))

    if target == "identity":
        f, rho = np.eye(n) * np.mean(np.diag(s)), 0.0
    else:
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        rbar = np.mean([s[i, j] / np.sqrt(s[i, i] * s[j, j]) for i, j in pairs])
        f = np.diag(np.diag(s))
        rho = sum(np.mean(noise[i][i] ** 2) for i in range(n))
        for i, j in pairs:
            f[i, j] = rbar * np.sqrt(s[i, i] * s[j, j])
            theta_ii = np.mean(noise[i][i] * noise[i][j])
            theta_jj = np.mean(noise[j][j] * noise[i][j])
            ratio = np.sqrt(s[j, j] / s[i, i])
            rho += rbar / 2 * (ratio * theta_ii + theta_jj / ratio)
    expected = np.clip((pi - rho) / np.sum((f - s) ** 2) / t, 0, 1)

    result = ledoit_wolf(x, target)
    assert 0 < expected < 1
    assert result.intensity == pytest.approx(expected, rel=1e-10)
    np.testing.assert_allclose(result.covariance, expected * f + (1 - expected) * s, rtol=1e-10)


@pytest.mark.parametrize("target", ["constant_correlation", "identity"])
def test_ledoit_wolf_beats_the_sample_when_data_is_short(target):
    rng = np.random.default_rng(3)
    n, t = 30, 40
    truth = factor_model(n, rng)
    ratios = []
    for _ in range(40):
        x = rng.multivariate_normal(np.zeros(n), truth, size=t)
        shrunk = np.linalg.norm(ledoit_wolf(x, target).covariance - truth)
        ratios.append(shrunk / np.linalg.norm(sample_covariance(x) - truth))
    assert np.mean(ratios) < 0.98
    # The conditioning gain is what an optimiser needs most.
    shrunk = ledoit_wolf(x, target).covariance
    assert condition_number(shrunk) < condition_number(sample_covariance(x)) / 5


def test_ledoit_wolf_intensity_vanishes_with_a_lot_of_data():
    rng = np.random.default_rng(4)
    truth = factor_model(5, rng)
    x = rng.multivariate_normal(np.zeros(5), truth, size=100_000)
    assert ledoit_wolf(x).intensity < 0.01


def test_ledoit_wolf_shrinks_fully_when_the_target_is_true():
    # Independent assets with equal variance: the identity target is the exact truth.
    rng = np.random.default_rng(5)
    assert ledoit_wolf(rng.normal(size=(50, 40)), "identity").intensity > 0.9


def test_marchenko_pastur_edges_contain_a_large_noise_spectrum():
    low, high = marchenko_pastur_bounds(500, 2000)
    assert (low, high) == pytest.approx((0.25, 2.25))  # q = 1/4
    x = np.random.default_rng(6).normal(size=(2000, 500))
    values = np.linalg.eigvalsh(x.T @ x / 2000)
    assert values[0] == pytest.approx(low, abs=0.03)
    assert values[-1] == pytest.approx(high, abs=0.06)


def test_denoising_pure_noise_leaves_no_correlation():
    counts = []
    for seed in range(30):
        x = np.random.default_rng(seed).normal(size=(500, 50))
        result = denoise_covariance(x)
        counts.append(result.n_signals)
        if result.n_signals == 0:
            corr = result.covariance / np.sqrt(np.outer(*[np.diag(result.covariance)] * 2))
            np.testing.assert_allclose(corr, np.eye(50), atol=1e-10)
    # A lone eigenvalue may cross the asymptotic edge, but rarely.
    assert np.mean(counts) < 0.35 and max(counts) <= 1


def test_denoising_finds_the_factors_and_gets_closer_to_the_truth():
    rng = np.random.default_rng(7)
    n, t = 60, 120
    sector = np.repeat(np.eye(3), 20, axis=0)
    truth = 0.3 + 0.3 * sector @ sector.T + 0.4 * np.eye(n)  # a market and three sectors
    x = rng.multivariate_normal(np.zeros(n), truth, size=t)
    result = denoise_covariance(x)
    sample = sample_covariance(x)
    assert result.n_signals == 3  # sector block matrix plus market has rank 3
    assert np.linalg.norm(result.covariance - truth) < np.linalg.norm(sample - truth)
    np.testing.assert_allclose(np.diag(result.covariance), np.diag(sample))
    assert condition_number(result.covariance) < condition_number(sample) / 5


def test_denoising_makes_a_rank_deficient_sample_invertible():
    x = np.random.default_rng(8).normal(size=(20, 40))
    assert condition_number(sample_covariance(x)) == np.inf
    assert condition_number(denoise_covariance(x).covariance) < 100


def test_condition_number_of_a_diagonal_matrix():
    assert condition_number(np.diag([1.0, 4.0, 10.0])) == pytest.approx(10.0)


def test_bad_inputs():
    x = np.ones((5, 2))
    with pytest.raises(ValueError, match="missing"):
        sample_covariance(np.array([[1.0, np.nan], [1.0, 2.0]]))
    with pytest.raises(ValueError, match="decay"):
        ewma_covariance(x, decay=0.0)
    with pytest.raises(ValueError, match="constant returns"):
        ledoit_wolf(x)
    with pytest.raises(ValueError, match="target"):
        ledoit_wolf(np.random.default_rng(0).normal(size=(9, 2)), "typo")
    with pytest.raises(ValueError, match="symmetric"):
        condition_number(np.array([[1.0, 0.5], [0.0, 1.0]]))
