import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import integrate, stats

from mini_quant.risk import (
    GarchParams,
    christoffersen_test,
    cornish_fisher_var,
    filtered_historical_var,
    gaussian_var,
    historical_var,
    kupiec_test,
    rolling_var,
    simulate_garch,
    student_t_var,
    var_exceedances,
)

LEVELS = st.floats(0.5, 0.995)


def test_historical_by_hand():
    # Losses are 1, 2, ..., 100.
    r = -np.arange(1.0, 101.0)
    result = historical_var(r, 0.95)
    assert result.var == 95.0  # 95% of the losses are <= 95
    assert result.es == pytest.approx(98.0)  # mean of 96..100
    # 2.5 days in the tail: 100, 99 and half of 98.
    assert historical_var(r, 0.975).es == pytest.approx((100 + 99 + 0.5 * 98) / 2.5)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(st.floats(-0.5, 0.5).map(lambda x: round(x, 4)), min_size=2, max_size=80),
    LEVELS.map(lambda x: round(x, 3)),
)
def test_historical_definitions(values, level):
    r = np.array(values)
    result = historical_var(r, level)
    n = len(r)
    # VaR is the smallest loss x with P(L <= x) >= level.
    smaller_losses = [x for x in -r if x < result.var]
    assert np.sum(-r <= result.var) >= level * n - 1e-6
    assert len(smaller_losses) < level * n + 1e-6
    # Rockafellar & Uryasev (2000): ES = VaR + E[(L - VaR)+] / (1 - level).
    formula = result.var + np.maximum(-r - result.var, 0).mean() / (1 - level)
    assert result.es == pytest.approx(formula, abs=1e-9)
    assert result.es >= result.var - 1e-12


def test_gaussian_reference_values():
    # Two points give an exact mean and standard deviation: 0.001 and 0.02.
    r = 0.001 + np.array([-1, 1]) * 0.02 / np.sqrt(2)
    result = gaussian_var(r, 0.99)
    # Textbook values for a standard normal at 99%: VaR 2.3263, ES 2.6652.
    assert result.var == pytest.approx(-0.001 + 0.02 * 2.3263, abs=1e-6)
    assert result.es == pytest.approx(-0.001 + 0.02 * 2.6652, abs=1e-6)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 1000), st.floats(0.8, 0.99))
def test_es_is_at_least_var_and_estimates_follow_scale_and_shift(seed, level):
    r = np.random.default_rng(seed).normal(0.0005, 0.01, 500)
    for estimator in [historical_var, gaussian_var, cornish_fisher_var]:
        base, moved = estimator(r, level), estimator(3 * r + 0.01, level)
        assert base.es >= base.var
        # Positive homogeneity and translation invariance of a risk measure.
        assert moved.var == pytest.approx(3 * base.var - 0.01, abs=1e-12)
        assert moved.es == pytest.approx(3 * base.es - 0.01, abs=1e-12)


def test_cornish_fisher_equals_gaussian_without_skew_or_excess_kurtosis():
    # A symmetric three-point sample with probability 1/6 on each side has kurtosis 3.
    r = np.repeat([-1.0, 0.0, 1.0], [100, 400, 100]) * 0.01
    cf, normal = cornish_fisher_var(r, 0.99), gaussian_var(r, 0.99)
    assert cf.var == pytest.approx(normal.var) and cf.es == pytest.approx(normal.es)


def test_cornish_fisher_is_more_accurate_than_gaussian_on_a_skewed_law():
    # Negated gamma: losses with a known, moderately skewed distribution (skew 0.63).
    law = stats.gamma(10)
    losses = law.ppf((np.arange(100_000) + 0.5) / 100_000)
    exact = law.ppf(0.99)
    cf = cornish_fisher_var(-losses, 0.99)
    assert cf.var == pytest.approx(exact, rel=0.002)
    assert abs(gaussian_var(-losses, 0.99).var - exact) > 10 * abs(cf.var - exact)
    exact_es = integrate.quad(law.ppf, 0.99, 1)[0] / 0.01
    assert cf.es == pytest.approx(exact_es, rel=0.005)


def test_cornish_fisher_es_is_the_average_of_var_over_the_tail():
    r = -np.random.default_rng(2).gamma(10, 0.001, 2000)
    average = integrate.quad(lambda u: cornish_fisher_var(r, u).var, 0.95, 1, limit=200)[0] / 0.05
    assert cornish_fisher_var(r, 0.95).es == pytest.approx(average, rel=1e-6)


def test_cornish_fisher_warns_outside_its_domain():
    r = np.concatenate([np.random.default_rng(0).normal(0, 0.001, 1000), [0.5]])
    with pytest.warns(UserWarning, match="unreliable"):
        cornish_fisher_var(r, 0.95)


def test_student_t_recovers_a_known_law():
    nu, scale = 4.0, 0.01
    r = 0.001 + scale * np.random.default_rng(3).standard_t(nu, 30_000)
    result = student_t_var(r, 0.99)
    exact_var = -0.001 + scale * stats.t.ppf(0.99, nu)
    exact_es = -0.001 + scale * integrate.quad(lambda u: stats.t.ppf(u, nu), 0.99, 1)[0] / 0.01
    assert result.var == pytest.approx(exact_var, rel=0.03)
    assert result.es == pytest.approx(exact_es, rel=0.04)
    assert gaussian_var(r, 0.99).es < 0.85 * exact_es  # what fat tails cost a normal model


def test_filtered_historical_follows_current_volatility():
    params = GarchParams(0.0, 1e-6, 0.10, 0.88)
    r, sigma = simulate_garch(params, 4000, np.random.default_rng(4))
    calm, storm = [t for t in (np.argmin(sigma[2000:]) + 2000, np.argmax(sigma[2000:]) + 2000)]
    for t in (calm, storm):
        # True one-day VaR for date t, known because we simulated the data.
        truth = sigma[t] * stats.norm.ppf(0.95)
        filtered = filtered_historical_var(r[:t], 0.95).var
        assert filtered == pytest.approx(truth, rel=0.15)
        assert abs(historical_var(r[:t], 0.95).var - truth) > 2 * abs(filtered - truth)


# --- backtests ----------------------------------------------------------------------


def hits(x: int, n: int) -> np.ndarray:
    return np.arange(n) < x


@pytest.mark.parametrize(
    ("level", "n", "first", "last"),
    [
        (0.99, 255, 0, 6),
        (0.99, 510, 2, 10),
        (0.99, 1000, 5, 16),
        (0.95, 255, 7, 20),
        (0.95, 510, 17, 35),
        (0.95, 1000, 38, 64),
    ],
)
def test_kupiec_published_non_rejection_regions(level, n, first, last):
    # Kupiec (1995), table reproduced in Jorion, "Value at Risk", at 95% test confidence.
    accepted = [x for x in range(n // 5) if kupiec_test(hits(x, n), level).p_value > 0.05]
    # The published table omits that zero exceedance in 255 days at 99% is itself rejected.
    accepted = [x for x in accepted if x >= first]
    assert accepted[-1] == last
    assert accepted[0] == first or (first == 0 and accepted[0] == 1)


def test_kupiec_has_the_right_size():
    # Exact size: sum the binomial probabilities of the rejected counts.
    n, x = 2000, np.arange(0, 300)
    rejected = np.array([kupiec_test(hits(k, n), 0.95).p_value < 0.05 for k in x])
    assert stats.binom.pmf(x, n, 0.05)[rejected].sum() == pytest.approx(0.05, abs=0.01)
    assert kupiec_test(hits(100, n), 0.95).statistic == pytest.approx(0.0, abs=1e-10)


def test_christoffersen_by_hand():
    # Transitions: 0->0 x4, 0->1 x2, 1->0 x1, 1->1 x2.
    h = np.array([0, 0, 0, 1, 1, 0, 0, 0, 1, 1])
    markov = (2 / 6) ** 2 * (4 / 6) ** 4 * (2 / 3) ** 2 * (1 / 3)
    single = (4 / 9) ** 4 * (5 / 9) ** 5
    result = christoffersen_test(h, 0.95)
    assert result.independence.statistic == pytest.approx(2 * np.log(markov / single))
    assert result.conditional_coverage.statistic == pytest.approx(
        result.independence.statistic + result.unconditional_coverage.statistic
    )


def test_christoffersen_detects_clusters_that_kupiec_misses():
    clustered = np.zeros(1000, dtype=bool)
    for start in range(0, 1000, 200):
        clustered[start + 50 : start + 60] = True  # 5% in total, but in five blocks
    result = christoffersen_test(clustered, 0.95)
    assert result.unconditional_coverage.p_value > 0.9
    assert result.independence.p_value < 1e-6
    assert result.conditional_coverage.p_value < 1e-6


def test_christoffersen_size_on_independent_hits():
    rng = np.random.default_rng(5)
    tests = [christoffersen_test(rng.random(2000) < 0.05, 0.95) for _ in range(1000)]
    # 1000 trials: standard error 0.7%.
    assert np.mean([t.independence.p_value < 0.05 for t in tests]) == pytest.approx(0.05, abs=0.025)
    size = np.mean([t.conditional_coverage.p_value < 0.05 for t in tests])
    assert size == pytest.approx(0.05, abs=0.025)


def test_no_exceedance_at_all_is_handled():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = christoffersen_test(np.zeros(500, dtype=bool), 0.99)
    assert result.independence.statistic == 0.0
    assert result.unconditional_coverage.statistic == pytest.approx(-1000 * np.log(0.99))


def test_rolling_var_uses_only_the_past_and_has_correct_coverage():
    dates = pd.bdate_range("2015-01-01", periods=2000)
    r = pd.Series(np.random.default_rng(6).normal(0, 0.01, 2000), index=dates)
    forecast = rolling_var(r, window=250, level=0.95)
    assert len(forecast) == 1750
    assert forecast["var"].iloc[0] == historical_var(r.iloc[:250], 0.95).var
    changed = r.copy()
    changed.iloc[1000:] *= 10
    # The forecast *for* date 1000 is made before seeing its return.
    other = rolling_var(changed, window=250, level=0.95)
    pd.testing.assert_frame_equal(other.loc[: dates[1000]], forecast.loc[: dates[1000]])
    assert kupiec_test(var_exceedances(r, forecast["var"]), 0.95).p_value > 0.05


def test_exceedances():
    r = pd.Series([-0.03, -0.02, 0.05])
    assert var_exceedances(r, 0.02).tolist() == [True, False, False]
    assert var_exceedances(r, pd.Series({1: 0.01, 2: 0.01})).tolist() == [True, False]
    with pytest.raises(ValueError, match="missing"):
        var_exceedances(r, pd.Series({1: np.nan}))


def test_bad_inputs():
    r = np.array([0.01, -0.01, 0.02])
    with pytest.raises(ValueError, match="confidence"):
        historical_var(r, 0.05)
    with pytest.raises(ValueError, match="two finite"):
        historical_var([0.01, np.nan])
    with pytest.raises(ValueError, match="vary"):
        gaussian_var(np.zeros(10))
    with pytest.raises(ValueError, match="booleans"):
        kupiec_test(np.array([0.5, 1.0]))
    with pytest.raises(ValueError, match="window"):
        rolling_var(pd.Series(r), window=3)
