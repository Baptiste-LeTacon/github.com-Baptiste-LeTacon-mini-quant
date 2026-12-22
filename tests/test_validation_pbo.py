import time
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from mini_quant.validation import probability_of_backtest_overfitting as pbo


def slow_reference(x: np.ndarray, n_splits: int):
    """Literal transcription of the algorithm: slice the data, recompute everything."""
    blocks = np.array_split(np.arange(len(x)), n_splits)
    rows = []
    for chosen in combinations(range(n_splits), n_splits // 2):
        inside = np.concatenate([blocks[b] for b in chosen])
        outside = np.setdiff1d(np.arange(len(x)), inside)
        is_sr = x[inside].mean(axis=0) / x[inside].std(axis=0, ddof=1)
        oos_sr = x[outside].mean(axis=0) / x[outside].std(axis=0, ddof=1)
        k = is_sr.argmax()
        w = rankdata(oos_sr)[k] / (x.shape[1] + 1)
        rows.append((k, is_sr[k], oos_sr[k], np.log(w / (1 - w))))
    return np.array(rows).T


@pytest.mark.parametrize("n_obs", [160, 163])  # equal and unequal blocks
def test_block_sums_give_the_same_result_as_recomputing(n_obs):
    x = np.random.default_rng(0).normal(0.05, 1.0, size=(n_obs, 7))
    r = pbo(x, n_splits=8)
    best, is_sr, oos_sr, logits = slow_reference(x, 8)
    np.testing.assert_array_equal(r.best_trial, best)
    np.testing.assert_allclose(r.is_sharpe_per_period, is_sr)
    np.testing.assert_allclose(r.oos_sharpe_per_period, oos_sr)
    np.testing.assert_allclose(r.logits, logits, atol=1e-12)
    assert r.pbo == pytest.approx(np.mean(logits <= 1e-12))
    assert r.prob_oos_loss == np.mean(oos_sr < 0)


def test_pure_noise_averages_one_half():
    rng = np.random.default_rng(1)
    values = [pbo(rng.normal(size=(200, 20)), n_splits=8).pbo for _ in range(600)]
    # One PBO is very noisy (std about 0.2), so only the average can be tested.
    standard_error = np.std(values) / np.sqrt(len(values))
    assert np.mean(values) == pytest.approx(0.5, abs=4 * standard_error)
    assert standard_error < 0.01


def test_one_skilled_strategy_among_noise():
    x = pd.DataFrame(np.random.default_rng(2).normal(size=(1000, 20))).add_prefix("s")
    x["s3"] += 0.2
    r = pbo(x)
    assert len(r.logits) == 12870
    assert r.pbo < 0.01
    assert r.prob_oos_loss < 0.01
    assert r.selection_frequency().index[0] == "s3"
    assert r.selection_frequency().sum() == pytest.approx(1.0)


def test_regime_dependent_strategies_are_worse_than_a_coin_flip():
    # Each strategy is brilliant in one block and loses in all the others: whatever
    # won in-sample has used up its good block and must disappoint out-of-sample.
    rng = np.random.default_rng(3)
    x = rng.normal(-0.2, 1.0, size=(800, 8))
    for k in range(8):
        x[100 * k : 100 * (k + 1), k] += 3.0
    r = pbo(x, n_splits=8)
    assert r.pbo > 0.99
    assert r.prob_oos_loss > 0.99


def test_leverage_does_not_change_the_result():
    x = np.random.default_rng(4).normal(0.02, 1, size=(200, 6))
    a, b = pbo(x, 6), pbo(x * np.array([0.01, 1, 5, 0.3, 2, 10]), 6)
    np.testing.assert_allclose(a.logits, b.logits)


def test_strategy_in_cash_for_half_the_history_scores_zero_there():
    x = np.random.default_rng(5).normal(-0.5, 1, size=(200, 3))
    x[:100, 0] = 0.0  # flat in blocks 0-1 of 4, while the others lose
    r = pbo(x, n_splits=4)
    assert np.isfinite(r.logits).all()
    # The first combination holds blocks 0 and 1 in-sample: flat (0) beats losing.
    assert r.best_trial[0] == 0
    assert r.is_sharpe_per_period[0] == 0.0


def test_full_size_run_is_fast():
    x = np.random.default_rng(6).normal(size=(2500, 100))
    start = time.perf_counter()
    pbo(x, n_splits=16)
    assert time.perf_counter() - start < 5.0  # about 0.1 s; the slack is for busy machines


@pytest.mark.parametrize(
    "x, n_splits",
    [
        (np.random.default_rng(0).normal(size=(100, 1)), 4),  # nothing to choose from
        (np.random.default_rng(0).normal(size=(100, 3)), 5),  # odd
        (np.random.default_rng(0).normal(size=(10, 3)), 8),  # too short
        (np.random.default_rng(0).normal(size=(100, 3)), 22),  # too many combinations
        (np.column_stack([np.zeros(100), np.arange(100)]), 4),  # never traded
    ],
)
def test_bad_inputs(x, n_splits):
    with pytest.raises(ValueError):
        pbo(x, n_splits)
