import numpy as np
import pytest

from mini_quant.microstructure import (
    GlostenMilgromParams,
    MarketMakingParams,
    NewsFlow,
    expected_profit_rate,
    glosten_milgrom_quotes,
    informed_half_spread,
    simulate_glosten_milgrom,
    simulate_news_flow,
    update_belief,
)


def within(sample, expected, n_errors=4.5):
    error = sample.std(ddof=1) / np.sqrt(len(sample))
    return abs(sample.mean() - expected) < n_errors * error


def test_belief_update_is_bayes_rule():
    # Written out in full: P(high | buy) = P(buy | high) P(high) / P(buy).
    b, a = 0.3, 0.4
    buy_high, buy_low = a + (1 - a) / 2, (1 - a) / 2
    assert update_belief(b, True, a) == pytest.approx(
        buy_high * b / (buy_high * b + buy_low * (1 - b))
    )
    assert update_belief(update_belief(b, True, a), False, a) == pytest.approx(b)


def test_opening_spread_is_the_informed_share_of_the_value_range():
    bid, ask = glosten_milgrom_quotes(GlostenMilgromParams(90, 110, 0.5, 0.25))
    assert ask - bid == pytest.approx(0.25 * 20)
    bid, ask = glosten_milgrom_quotes(GlostenMilgromParams(informed_share=0.0))
    assert ask == bid == 100


@pytest.fixture(scope="module")
def gm():
    return simulate_glosten_milgrom(
        GlostenMilgromParams(prior=0.4), 150, 20_000, np.random.default_rng(0)
    )


def test_maker_breaks_even_overall_and_loses_to_the_informed(gm):
    assert within(gm.maker_profit.sum(axis=1), 0.0)
    assert gm.maker_profit[gm.informed].max() <= 0
    assert gm.maker_profit[~gm.informed].mean() > 0


def test_prices_are_a_martingale_and_reveal_the_value(gm):
    for i in (10, 50, 149):
        assert within(gm.belief[:, i], 0.4)
    mid = (gm.bid + gm.ask) / 2
    assert np.abs(mid[:, -1] - gm.value).mean() < 0.02
    assert gm.spread[:, -1].mean() < 0.05 * gm.spread[:, 0].mean()


@pytest.mark.parametrize(
    ("rate", "jump"), [(0, 2), (20, 2), (35, 5), (60, 2), (60, 0.3), (500, 1.5), (5, 0.8)]
)
def test_informed_half_spread_maximises_the_profit_rate(rate, jump):
    # Brute force: the profit curve can have two peaks, so scan it instead of descending.
    news = NewsFlow(rate, jump)
    grid = np.linspace(0, 8, 800_001)
    best = grid[np.argmax(expected_profit_rate(grid, 1.5, 140, news))]
    assert informed_half_spread(1.5, 140, news) == pytest.approx(best, abs=2e-4)


@pytest.mark.parametrize("aware", [True, False])
def test_simulated_profit_matches_the_closed_form(aware):
    # Without skew, and with gamma close to 0, the half-spread is constant.
    p, news = MarketMakingParams(dt=0.001, gamma=1e-8), NewsFlow(15, 3)
    r = simulate_news_flow(p, news, aware, False, 20_000, np.random.default_rng(1))
    half = informed_half_spread(p.k, p.arrival_rate, news) if aware else 1 / p.k
    np.testing.assert_allclose(r.half_spread, half, rtol=1e-6)
    assert half < news.jump  # informed traders are active in both cases
    assert within(r.pnl, expected_profit_rate(half, p.k, p.arrival_rate, news))
    share = 15 / (15 + 2 * p.arrival_rate * np.exp(-p.k * half))
    assert r.markout == pytest.approx(share * news.jump, abs=0.02)


def test_skewing_quotes_does_not_create_profit_from_news():
    # The mid is a martingale, so managing inventory can only cost margin on average.
    p, news = MarketMakingParams(dt=0.001), NewsFlow(60, 2)
    skewed, centred = (
        simulate_news_flow(p, news, False, s, 10_000, np.random.default_rng(4))
        for s in (True, False)
    )
    assert skewed.pnl.mean() < centred.pnl.mean() + 2
    assert skewed.pnl.std() < centred.pnl.std()


def test_ignoring_informed_traders_turns_profit_into_loss():
    aware, naive = (
        simulate_news_flow(
            news=NewsFlow(80, 2), aware=a, n_paths=3000, rng=np.random.default_rng(2)
        )
        for a in (True, False)
    )
    assert naive.pnl.mean() < 0 < aware.pnl.mean()
    assert aware.n_fills.mean() < naive.n_fills.mean()


def test_without_news_awareness_changes_nothing():
    a, b = (
        simulate_news_flow(news=NewsFlow(0.0), aware=x, n_paths=50, rng=np.random.default_rng(3))
        for x in (True, False)
    )
    np.testing.assert_allclose(a.pnl, b.pnl, atol=1e-9)


def test_bad_inputs_are_rejected():
    with pytest.raises(ValueError, match="low < high"):
        GlostenMilgromParams(low=2, high=1)
    with pytest.raises(ValueError, match="rate and jump"):
        NewsFlow(-1)
    with pytest.raises(ValueError, match="dt is too large"):
        simulate_news_flow(MarketMakingParams(dt=0.005))
