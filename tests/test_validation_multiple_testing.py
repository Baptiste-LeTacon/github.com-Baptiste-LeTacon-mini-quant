import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats
from statsmodels.stats.multitest import multipletests

from mini_quant.validation import benjamini_hochberg, bonferroni, haircut_sharpe, holm

p_lists = st.lists(st.floats(0, 1), min_size=1, max_size=40)


@settings(max_examples=60, deadline=None)
@given(p_lists)
def test_adjusted_p_values_match_statsmodels(p):
    for ours, theirs in (
        (bonferroni, "bonferroni"),
        (holm, "holm"),
        (benjamini_hochberg, "fdr_bh"),
    ):
        np.testing.assert_allclose(ours(p), multipletests(p, method=theirs)[1], atol=1e-14)


@settings(max_examples=100, deadline=None)
@given(p_lists)
def test_order_of_severity(p):
    raw, bh, h, bonf = np.array(p), benjamini_hochberg(p), holm(p), bonferroni(p)
    eps = 1e-12
    assert (raw <= bh + eps).all() and (bh <= h + eps).all() and (h <= bonf + eps).all()


def test_error_rates_under_known_truth():
    # 45 worthless strategies and 5 real ones, 3000 times.
    rng = np.random.default_rng(0)
    z = rng.normal(size=(3000, 50))
    z[:, :5] += 3.5
    p = stats.norm.sf(z)
    any_false = {bonferroni: 0, holm: 0}
    false_share = 0.0
    for row in p:
        for method in any_false:
            any_false[method] += (method(row)[5:] <= 0.05).any()
        found = benjamini_hochberg(row) <= 0.05
        false_share += found[5:].sum() / max(found.sum(), 1)
    four_se = 4 * np.sqrt(0.05 * 0.95 / 3000)
    assert any_false[bonferroni] / 3000 < 0.05 + four_se
    assert any_false[holm] / 3000 < 0.05 + four_se
    # With independent tests the FDR of BH is exactly level * share of true nulls.
    assert false_share / 3000 == pytest.approx(0.05 * 45 / 50, abs=0.01)


# --------------------------------------------------------------- Sharpe haircut


def test_haircut_by_hand():
    # Annual Sharpe 0.75, 240 months: t = 0.75 * sqrt(20) = 3.354, p = 0.0008,
    # times 200 trials = 0.16, whose z-score is 1.41, i.e. 0.314 a year.
    r = haircut_sharpe([0.75 / np.sqrt(12)], 240, method="bonferroni", n_trials=200).iloc[0]
    assert r["p_value"] == pytest.approx(0.0008, abs=5e-5)
    assert r["p_adjusted"] == pytest.approx(0.16, abs=0.005)
    assert r["haircut_sharpe_per_period"] * np.sqrt(12) == pytest.approx(0.314, abs=0.005)
    assert r["haircut"] == pytest.approx(0.58, abs=0.01)


def test_single_test_has_no_haircut():
    r = haircut_sharpe([0.1], 500)
    assert r["haircut"].iloc[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("method", ["bonferroni", "holm", "bh"])
def test_haircut_shrinks_toward_zero_and_keeps_labels(method):
    sharpes = pd.Series({"a": 0.2, "b": -0.15, "c": 0.01, "d": 0.0, "e": 5.0})
    r = haircut_sharpe(sharpes, 500, method=method)
    assert list(r.index) == list("abcde")
    assert r["haircut"].between(0, 1).all()
    assert (r["haircut_sharpe_per_period"] * sharpes >= 0).all()  # the sign never flips
    assert r.loc["e", "haircut_sharpe_per_period"] == pytest.approx(5.0)  # p underflows to 0


def test_strong_sharpes_lose_proportionally_less():
    # Harvey & Liu (2015): the haircut is not linear, hence no "50% rule".
    r = haircut_sharpe([0.15, 0.20, 0.30], 500, method="bonferroni", n_trials=100)
    assert (
        r["haircut"].is_monotonic_decreasing and r["haircut"].iloc[0] > r["haircut"].iloc[2] + 0.1
    )


def test_bad_inputs():
    for p in ([], [0.5, 1.2], [-0.1], [np.nan]):
        with pytest.raises(ValueError):
            holm(p)
    with pytest.raises(ValueError):
        haircut_sharpe([0.1], 100, method="magic")
    with pytest.raises(ValueError):
        haircut_sharpe([0.1], 100, method="bh", n_trials=10)
    with pytest.raises(ValueError):
        haircut_sharpe([0.1, 0.2], 100, method="bonferroni", n_trials=1)
