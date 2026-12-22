import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import trapezoid

from mini_quant.options import (
    binomial_price,
    bs_price,
    geometric_asian_price,
    longstaff_schwartz_put,
    mc_asian,
    mc_european,
)

ARGS = (100.0, 105.0, 1.0, 0.05, 0.25, 0.02)  # spot, strike, maturity, rate, sigma, q

# ---------------------------------------------------------------- trees


@pytest.mark.parametrize("kind", ["call", "put"])
def test_tree_converges_to_black_scholes_at_rate_one_over_n(kind):
    exact = bs_price(*ARGS, kind)
    errors = []
    for n in (50, 200, 800):
        # Averaging n and n + 1 steps removes the odd-even zigzag.
        tree = np.mean([binomial_price(*ARGS, kind, steps=m) for m in (n, n + 1)])
        errors.append(abs(tree - exact))
    assert errors[-1] < 5e-3
    # The error envelope is C / n: n * error stays bounded.
    assert max(n * e for n, e in zip((50, 200, 800), errors)) < 5.0


def test_one_step_tree_by_hand():
    # u = e^0.2, d = e^-0.2, r = 0: p = (1 - d) / (u - d), call payoff only in the up state.
    u, d = np.exp(0.2), np.exp(-0.2)
    expected = (1 - d) / (u - d) * (100 * u - 100)
    assert binomial_price(100, 100, 1, 0.0, 0.2, steps=1) == pytest.approx(expected)


@settings(max_examples=40)
@given(st.floats(60, 150), st.floats(0.1, 2), st.floats(0, 0.1), st.floats(0.1, 0.6))
def test_american_option_inequalities(s, t, r, vol):
    american = binomial_price(s, 100, t, r, vol, kind="put", american=True, steps=100)
    european = binomial_price(s, 100, t, r, vol, kind="put", steps=100)
    assert american >= european - 1e-10
    assert american >= max(100 - s, 0) - 1e-10
    # Without dividends a call is never exercised early (Merton, 1973).
    call = binomial_price(s, 100, t, r, vol, american=True, steps=100)
    assert call == pytest.approx(binomial_price(s, 100, t, r, vol, steps=100), abs=1e-9)


def test_american_call_with_dividends_is_worth_more():
    args = (100, 90, 1.0, 0.02, 0.2, 0.10)
    assert binomial_price(*args, american=True) > binomial_price(*args) + 0.5


def test_tree_rejects_arbitrage_and_bad_input():
    with pytest.raises(ValueError, match="increase steps"):
        binomial_price(100, 100, 1, 0.5, 0.05, steps=2)
    with pytest.raises(ValueError, match="positive"):
        binomial_price(100, 100, 0, 0.05, 0.2)


# ---------------------------------------------------------------- Monte Carlo


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("antithetic", [True, False])
@pytest.mark.parametrize("control", [True, False])
def test_mc_european_within_standard_errors(kind, antithetic, control):
    rng = np.random.default_rng(1)
    mc = mc_european(*ARGS, kind, 40_000, antithetic, control, rng)
    assert abs(mc.price - bs_price(*ARGS, kind)) < 4 * mc.std_error
    if not (antithetic or control):
        assert mc.variance_ratio == pytest.approx(1.0)
    else:
        # The payoff is monotone in the normal draw, so both methods must reduce the variance.
        assert mc.variance_ratio > 1.1


@pytest.mark.parametrize("antithetic, control", [(True, True), (True, False), (False, True)])
def test_reported_standard_error_and_ratio_are_honest(antithetic, control):
    # Repeat the experiment: the spread of the estimates must match the reported error,
    # and the reported gain must match the gain actually observed.
    rng = np.random.default_rng(2)
    runs = [mc_european(*ARGS, "call", 2_000, antithetic, control, rng) for _ in range(1500)]
    plain = [mc_european(*ARGS, "call", 2_000, False, False, rng).price for _ in range(1500)]
    prices = np.array([r.price for r in runs])
    # A standard deviation from 1500 draws is known within about 2% (1 sigma).
    assert prices.std() == pytest.approx(np.mean([r.std_error for r in runs]), rel=0.08)
    ratio = np.var(plain) / np.var(prices)
    assert np.mean([r.variance_ratio for r in runs]) == pytest.approx(ratio, rel=0.16)


def test_asian_with_one_fixing_is_european():
    assert geometric_asian_price(*ARGS, "put", n_fixings=1) == pytest.approx(bs_price(*ARGS, "put"))
    mc = mc_asian(*ARGS, "call", n_fixings=1, n_paths=2_000, rng=np.random.default_rng(0))
    # The control is then the payoff itself, so the answer is exact.
    assert mc.price == pytest.approx(bs_price(*ARGS), abs=1e-10)


def test_asian_two_fixings_against_quadrature():
    # Given S1, the average (S1 + S2) / 2 - K is a European call on S2 / 2 with strike
    # 2K - S1, so one integral over S1 gives the exact arithmetic price.
    s, k, t, r, vol, q = ARGS
    h = t / 2
    z = np.linspace(-9, 9, 40_001)
    s1 = s * np.exp((r - q - vol**2 / 2) * h + vol * np.sqrt(h) * z)
    k2 = 2 * k - s1
    live = k2 > 0
    inner = np.empty_like(s1)
    inner[live] = bs_price(s1[live], k2[live], h, r, vol, q) / 2
    # Negative strike: always exercised, so the value is that of a forward.
    inner[~live] = (s1[~live] * np.exp(-q * h) - k2[~live] * np.exp(-r * h)) / 2
    density = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
    exact = np.exp(-r * h) * trapezoid(inner * density, z)
    mc = mc_asian(*ARGS, "call", n_fixings=2, n_paths=100_000, rng=np.random.default_rng(3))
    assert mc.std_error < 0.005
    assert abs(mc.price - exact) < 4 * mc.std_error


def test_asian_control_variate_agrees_with_plain_and_is_much_better():
    kwargs = {"n_fixings": 12, "n_paths": 40_000}
    plain = mc_asian(
        *ARGS, antithetic=False, control_variate=False, rng=np.random.default_rng(4), **kwargs
    )
    smart = mc_asian(*ARGS, rng=np.random.default_rng(5), **kwargs)
    assert abs(plain.price - smart.price) < 4 * np.hypot(plain.std_error, smart.std_error)
    assert smart.variance_ratio > 200
    # The arithmetic mean is at least the geometric mean, path by path.
    assert smart.price > geometric_asian_price(*ARGS)


# Finite-difference values of the American put in Longstaff & Schwartz (2001), Table 1:
# K = 40, r = 6%, 50 exercise dates per year.
@pytest.mark.parametrize(
    "spot, sigma, maturity, reference",
    [(36, 0.2, 1, 4.478), (40, 0.2, 1, 2.314), (44, 0.2, 1, 1.110), (36, 0.4, 1, 7.101)],
)
def test_longstaff_schwartz_matches_the_paper(spot, sigma, maturity, reference):
    mc = longstaff_schwartz_put(
        spot, 40, maturity, 0.06, sigma, n_paths=60_000, rng=np.random.default_rng(6)
    )
    # 0.01 covers the regression bias; the paper reports differences of that size.
    assert abs(mc.price - reference) < 3 * mc.std_error + 0.01
    # Same contract, exercisable at any time, on a tree: at least as valuable.
    tree = binomial_price(spot, 40, maturity, 0.06, sigma, kind="put", american=True)
    assert mc.price < tree + 3 * mc.std_error


def test_longstaff_schwartz_single_date_is_european():
    mc = longstaff_schwartz_put(
        36, 40, 1, 0.06, 0.2, n_exercise_dates=1, n_paths=40_000, rng=np.random.default_rng(7)
    )
    # Immediate exercise is worth 4.00, more than the European put at 3.844.
    assert bs_price(36, 40, 1, 0.06, 0.2, kind="put") == pytest.approx(3.844, abs=5e-4)
    assert mc.price == 4.0 and mc.std_error == 0.0
    mc = longstaff_schwartz_put(
        40, 40, 1, 0.06, 0.2, n_exercise_dates=1, n_paths=40_000, rng=np.random.default_rng(7)
    )
    exact = bs_price(40, 40, 1, 0.06, 0.2, kind="put")
    assert abs(mc.price - exact) < 4 * mc.std_error


def test_mc_is_reproducible_and_validates():
    a, b = (mc_european(*ARGS, n_paths=100, rng=np.random.default_rng(8)) for _ in range(2))
    assert a == b
    with pytest.raises(ValueError, match="even"):
        mc_european(*ARGS, n_paths=101)
    with pytest.raises(ValueError, match="n_fixings"):
        mc_asian(*ARGS, n_fixings=0)
