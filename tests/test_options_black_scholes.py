import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import trapezoid

from mini_quant.options import (
    black_implied_vol,
    black_price,
    bs_greeks,
    bs_price,
    implied_forward,
    implied_vol,
)

spots = st.floats(50, 200)
strikes = st.floats(50, 200)
maturities = st.floats(0.02, 5)
rates = st.floats(-0.02, 0.10)
yields = st.floats(0.0, 0.08)
vols = st.floats(0.05, 1.5)


def test_textbook_value():
    # Hull, "Options, Futures and Other Derivatives": S=42, K=40, r=10%, sigma=20%, T=0.5.
    assert bs_price(42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.76, abs=0.005)
    assert bs_price(42, 40, 0.5, 0.10, 0.20, kind="put") == pytest.approx(0.81, abs=0.005)


def test_price_is_the_integral_of_the_payoff():
    # Independent route: integrate the payoff against the normal density by quadrature.
    s, k, t, r, vol, q = 100.0, 110.0, 0.7, 0.03, 0.25, 0.01
    z = np.linspace(-12, 12, 400_001)
    terminal = s * np.exp((r - q - vol**2 / 2) * t + vol * np.sqrt(t) * z)
    density = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
    expected = np.exp(-r * t) * trapezoid(np.maximum(terminal - k, 0) * density, z)
    assert bs_price(s, k, t, r, vol, q) == pytest.approx(expected, abs=1e-7)


@given(spots, strikes, maturities, rates, vols, yields)
def test_put_call_parity_and_bounds(s, k, t, r, vol, q):
    call = bs_price(s, k, t, r, vol, q, "call")
    put = bs_price(s, k, t, r, vol, q, "put")
    pv_spot, pv_strike = s * np.exp(-q * t), k * np.exp(-r * t)
    assert call - put == pytest.approx(pv_spot - pv_strike, abs=1e-10)
    assert max(pv_spot - pv_strike, 0) - 1e-10 <= call <= pv_spot + 1e-10


def test_zero_vol_and_zero_maturity_give_discounted_intrinsic():
    k = np.array([90.0, 100.0, 110.0])
    np.testing.assert_allclose(black_price(100, k, 1.0, 0.0, 0.9), [9.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(black_price(100, k, 0.0, 0.2, 1.0, "put"), [0.0, 0.0, 10.0])


@settings(max_examples=60)
@given(spots, strikes, st.floats(0.1, 3), rates, st.floats(0.1, 1.0), yields)
def test_greeks_match_finite_differences(s, k, t, r, vol, q):
    for kind in ("call", "put"):
        g = bs_greeks(s, k, t, r, vol, q, kind)

        def price(ds=0.0, dt=0.0, dr=0.0, dv=0.0, kind=kind):
            return bs_price(s + ds, k, t + dt, r + dr, vol + dv, q, kind)

        h, e = 2e-4 * s, 1e-4
        # h balances the O(h^2) truncation error against rounding, amplified by 1 / h^2.
        assert g.delta == pytest.approx((price(ds=h) - price(ds=-h)) / (2 * h), abs=1e-4)
        gamma = (price(ds=h) - 2 * price() + price(ds=-h)) / h**2
        assert g.gamma * s == pytest.approx(gamma * s, abs=1e-3)
        assert g.vega == pytest.approx((price(dv=e) - price(dv=-e)) / (2 * e), abs=1e-4 * s)
        assert g.rho == pytest.approx((price(dr=e) - price(dr=-e)) / (2 * e), abs=1e-4 * s)
        # Theta is the derivative in calendar time: maturity shrinks as time passes.
        assert g.theta == pytest.approx(-(price(dt=e) - price(dt=-e)) / (2 * e), abs=1e-4 * s)


@given(spots, strikes, maturities, rates, vols, yields)
def test_greeks_satisfy_the_black_scholes_equation(s, k, t, r, vol, q):
    # theta + (r - q) S delta + sigma^2 S^2 gamma / 2 = r V links all the Greeks exactly.
    for kind in ("call", "put"):
        g = bs_greeks(s, k, t, r, vol, q, kind)
        left = g.theta + (r - q) * s * g.delta + 0.5 * vol**2 * s**2 * g.gamma
        assert left == pytest.approx(r * bs_price(s, k, t, r, vol, q, kind), abs=1e-8)


# ---------------------------------------------------------------- implied vol


@given(st.floats(-6, 6), maturities, st.floats(0.03, 2.0))
def test_implied_vol_round_trip_out_of_the_money(z, t, vol):
    # Up to 6 standard deviations from the money, where prices are about 1e-10.
    k = 100 * np.exp(z * vol * np.sqrt(t))
    kind = "call" if k >= 100 else "put"
    price = black_price(100, k, t, vol, 0.95, kind)
    assert black_implied_vol(price, 100, k, t, 0.95, kind) == pytest.approx(vol, rel=1e-7)


def test_implied_vol_recovers_astronomically_small_prices():
    k = np.array([200.0, 400.0])
    price = black_price(100, k, 0.25, 0.1)
    assert price[0] < 1e-40
    vol = black_implied_vol(price, 100, k, 0.25)
    assert vol[0] == pytest.approx(0.1, rel=1e-8)


@given(st.floats(-3, 3), maturities, st.floats(0.05, 1.5))
def test_implied_vol_in_the_money_is_as_good_as_the_price(z, t, vol):
    # The intrinsic value hides the time value, so the best possible error is
    # (rounding of the price) / vega. We allow a small multiple of that.
    f, k = 100.0, 100 * np.exp(z * vol * np.sqrt(t))
    kind = "put" if k >= f else "call"
    price = black_price(f, k, t, vol, 1.0, kind)
    vega = bs_greeks(f, k, t, 0.0, vol).vega
    tolerance = 1e-12 + 50 * np.finfo(float).eps * max(f, k) / vega
    assert abs(black_implied_vol(price, f, k, t, 1.0, kind) - vol) < tolerance


def test_implied_vol_is_nan_outside_no_arbitrage_bounds():
    # Bounds with F=100, D=0.9: call K=80 in (18, 90), put K=120 in (18, 108).
    price = np.array([17.9, 18.0, 90.0, 95.0, -1.0, np.nan])
    assert np.isnan(black_implied_vol(price, 100, 80, 1.0, 0.9)).all()
    price = np.array([17.9, 18.0, 108.0, 110.0])
    assert np.isnan(black_implied_vol(price, 100, 120, 1.0, 0.9, "put")).all()
    assert np.isfinite(black_implied_vol([18.1, 89.0], 100, 80, 1.0, 0.9)).all()


def test_implied_vol_from_spot_broadcasts():
    k = np.linspace(80, 120, 9)
    t = np.array([[0.25], [1.0]])
    kind = np.where(k > 100, "call", "put")
    price = bs_price(100, k, t, 0.04, 0.3, 0.02, kind)
    assert price.shape == (2, 9)
    np.testing.assert_allclose(implied_vol(price, 100, k, t, 0.04, 0.02, kind), 0.3, rtol=1e-12)


def test_bad_inputs_raise():
    with pytest.raises(ValueError, match="kind"):
        bs_price(100, 100, 1, 0, 0.2, kind="straddle")
    with pytest.raises(ValueError, match="strike"):
        bs_price(100, -1, 1, 0, 0.2)
    with pytest.raises(ValueError, match="sigma"):
        bs_price(100, 100, 1, 0, -0.2)
    with pytest.raises(ValueError, match="maturity"):
        bs_greeks(100, 100, 0, 0, 0.2)


# ---------------------------------------------------------------- parity


def _chain(forward, discount, t, smile=True):
    k = np.arange(80.0, 121.0, 1.0)
    vol = 0.2 - 0.3 * np.log(k / forward) if smile else np.full(len(k), 0.2)
    calls = black_price(forward, k, t, vol, discount, "call")
    return k, calls, black_price(forward, k, t, vol, discount, "put")


def test_implied_forward_is_exact_whatever_the_smile():
    fit = implied_forward(*_chain(101.3, 0.97, 0.75))
    assert fit.forward == pytest.approx(101.3, abs=1e-9)
    assert fit.discount == pytest.approx(0.97, abs=1e-10)
    assert fit.rate(0.75) == pytest.approx(-np.log(0.97) / 0.75, abs=1e-9)
    assert fit.residual < 1e-9
    assert fit.n_strikes < 41  # only the neighbourhood of the money is used


def test_implied_forward_ignores_bad_quotes():
    k, c, p = _chain(101.3, 0.97, 0.75)
    c[20] += 15.0  # stale call at K=100, inside the window
    p[23] = 0.0  # missing bid at K=103
    c[2] = p[2]  # corrupted far strike that pretends to be at the money
    c[5] = np.nan
    fit = implied_forward(k, c, p)
    assert fit.forward == pytest.approx(101.3, abs=1e-8)
    assert fit.discount == pytest.approx(0.97, abs=1e-8)


def test_implied_forward_with_noise_and_known_discount():
    k, c, p = _chain(101.3, 0.99, 0.1)
    noise = np.random.default_rng(0).uniform(-0.02, 0.02, (2, len(k)))
    fit = implied_forward(k, c + noise[0], p + noise[1], discount=0.99)
    # |C - P| noise is at most 0.04, so each strike pins F within 0.04 / D.
    assert abs(fit.forward - 101.3) < 0.041
    assert fit.discount == 0.99


def test_implied_forward_rejects_unusable_input():
    with pytest.raises(ValueError, match="not enough"):
        implied_forward([100], [5], [5])
    with pytest.raises(ValueError, match="same length"):
        implied_forward([100, 101], [5], [5])
    with pytest.raises(ValueError, match="parity"):
        implied_forward([99, 100, 101], [1, 2, 3], [3, 2, 1])
