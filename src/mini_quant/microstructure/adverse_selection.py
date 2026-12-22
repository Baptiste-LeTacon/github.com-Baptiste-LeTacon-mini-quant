"""Adverse selection: what happens when some traders know more than the market maker.

A market maker earns the spread from people who trade for their own reasons, and loses to
people who trade because they know where the price is going. It cannot tell them apart, so
it must charge everyone. This is the second reason for a bid-ask spread, next to the
inventory risk of ``market_making``. Two models, from pure theory to practice:

1. Glosten & Milgrom (1985): the maker learns from the orders themselves. Someone buys?
   Then the asset is a bit more likely to be worth buying.
2. Sniping: the Avellaneda-Stoikov maker of ``market_making``, hit by traders who see the
   news just before it does, in the spirit of Copeland & Galai (1983).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import lambertw

from mini_quant.microstructure.market_making import (
    MarketMakingParams,
    optimal_spread,
    reservation_price,
)

# --- Glosten-Milgrom -------------------------------------------------------------


@dataclass(frozen=True)
class GlostenMilgromParams:
    """The asset is worth ``low`` or ``high``, and only informed traders know which.

    Attributes:
        low, high: the two possible values.
        prior: probability of ``high`` before trading starts.
        informed_share: probability that the next trader is informed. Informed traders buy
            if the value is high and sell if it is low; the others toss a coin.
    """

    low: float = 99.0
    high: float = 101.0
    prior: float = 0.5
    informed_share: float = 0.3

    def __post_init__(self) -> None:
        if not self.low < self.high:
            raise ValueError("need low < high")
        if not 0 < self.prior < 1:
            raise ValueError("prior must be strictly between 0 and 1")
        if not 0 <= self.informed_share < 1:
            raise ValueError("informed_share must be in [0, 1)")


def update_belief(
    belief: float | np.ndarray, is_buy: bool | np.ndarray, informed_share: float
) -> float | np.ndarray:
    """Probability of ``high`` after seeing one order (Bayes' rule).

    A buy has probability (1 + a) / 2 if the value is high and (1 - a) / 2 if it is low, with
    a the informed share. The odds are therefore multiplied by (1 + a) / (1 - a) after a buy
    and divided by it after a sell.
    """
    a = np.where(is_buy, informed_share, -informed_share)
    b = np.asarray(belief, dtype=float)
    return (b * (1 + a) / (b * (1 + a) + (1 - b) * (1 - a)))[()]


def glosten_milgrom_quotes(
    params: GlostenMilgromParams, belief: float | np.ndarray | None = None
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Bid and ask that make zero expected profit on the next trade.

    Formula::

        ask = E[value | next order is a buy]
        bid = E[value | next order is a sell]

    At a belief of 1/2 the spread is informed_share * (high - low): with nobody informed it
    is zero, since this maker has no costs and no inventory risk.
    """
    b = params.prior if belief is None else belief
    width = params.high - params.low
    ask = params.low + width * update_belief(b, True, params.informed_share)
    bid = params.low + width * update_belief(b, False, params.informed_share)
    return bid, ask


@dataclass(frozen=True)
class GlostenMilgromResult:
    """Arrays of shape (paths, trades), except where noted."""

    value: np.ndarray  # true value of each path, shape (paths,)
    is_buy: np.ndarray
    informed: np.ndarray  # who really sent each order; the maker never sees this
    bid: np.ndarray
    ask: np.ndarray
    belief: np.ndarray  # probability of "high" before each trade
    maker_profit: np.ndarray  # per trade, measured against the true value

    @property
    def spread(self) -> np.ndarray:
        return self.ask - self.bid


def simulate_glosten_milgrom(
    params: GlostenMilgromParams | None = None,
    n_trades: int = 100,
    n_paths: int = 1000,
    rng: np.random.Generator | None = None,
) -> GlostenMilgromResult:
    """Simulate a sequence of single-unit trades.

    On average the maker breaks even, losing to the informed exactly what it earns from the
    others. Prices converge to the true value and the spread closes: trading is how private
    information ends up in the price.
    """
    p = params or GlostenMilgromParams()
    if n_trades < 1 or n_paths < 1:
        raise ValueError("n_trades and n_paths must be at least 1")
    rng = rng or np.random.default_rng()

    is_high = rng.random(n_paths) < p.prior
    value = np.where(is_high, p.high, p.low)
    informed = rng.random((n_paths, n_trades)) < p.informed_share
    coin = rng.random((n_paths, n_trades)) < 0.5
    is_buy = np.where(informed, is_high[:, None], coin)

    belief = np.empty((n_paths, n_trades))
    current = np.full(n_paths, p.prior)
    for i in range(n_trades):
        belief[:, i] = current
        current = np.asarray(update_belief(current, is_buy[:, i], p.informed_share))
    bid, ask = glosten_milgrom_quotes(p, belief)
    profit = np.where(is_buy, ask - value[:, None], value[:, None] - bid)
    return GlostenMilgromResult(value, is_buy, informed, bid, ask, belief, profit)


# --- News traders against an Avellaneda-Stoikov maker -----------------------------


@dataclass(frozen=True)
class NewsFlow:
    """News moves the mid by +jump or -jump, and an informed trader acts just before.

    The informed trader takes the maker's quote only when it is worth it, i.e. when the
    quote is closer to the mid than ``jump``. News arrives whatever the maker does, so the
    mid remains unpredictable. (Letting the price jump after a random share of the maker's
    own fills looks simpler, but then a maker could push the price by choosing its quotes,
    and earn money from "informed" traders.)

    Attributes:
        rate: number of news per unit of time.
        jump: size of the move, in price units.
    """

    rate: float = 60.0
    jump: float = 2.0

    def __post_init__(self) -> None:
        if not (self.rate >= 0 and self.jump >= 0):
            raise ValueError("rate and jump must be >= 0")


def expected_profit_rate(
    half_spread: float | np.ndarray, k: float, arrival_rate: float, news: NewsFlow
) -> float | np.ndarray:
    """Expected profit per unit of time of a maker quoting mid +/- half_spread.

    Formula, with d the half-spread::

        2 * A * exp(-k * d) * d   -   rate * max(jump - d, 0)
        earned from the uninformed    lost to the informed
    """
    d = np.asarray(half_spread, dtype=float)
    earned = 2 * arrival_rate * np.exp(-k * d) * d
    return (earned - news.rate * np.maximum(news.jump - d, 0.0))[()]


def informed_half_spread(k: float, arrival_rate: float, news: NewsFlow) -> float:
    """Half-spread that maximises ``expected_profit_rate``.

    Without news it is 1 / k. With news there are two candidates:

    * accept being hit and charge everybody more. Setting the derivative to zero gives
      ``u = c * exp(u)`` with ``u = k * d - 1`` and ``c = e * rate / (2 * A)``, hence::

          d = (1 - W(-c)) / k          W: the Lambert function

    * quote at the distance ``jump``, where informed traders gain nothing and stay away.

    The first has no solution when news is too frequent (c > 1 / e): the second then wins.
    """
    if not (k > 0 and arrival_rate > 0):
        raise ValueError("k and arrival_rate must be > 0")
    candidates = [max(news.jump, 1.0 / k)]
    c = np.e * news.rate / (2.0 * arrival_rate)
    if c <= 1.0 / np.e:
        interior = float((1.0 - lambertw(-c).real) / k)
        if interior < news.jump:
            candidates.append(interior)
    return max(candidates, key=lambda d: expected_profit_rate(d, k, arrival_rate, news))


@dataclass(frozen=True)
class NewsFlowResult:
    """One entry per simulated session, except ``markout`` and ``half_spread``."""

    pnl: np.ndarray
    final_inventory: np.ndarray
    n_fills: np.ndarray
    n_informed: np.ndarray  # fills by informed traders; a real maker never sees this
    # Average move of the mid against the maker right after a fill. This is what a real maker
    # can measure to find out how informed its counterparties are.
    markout: float
    half_spread: np.ndarray = field(repr=False)  # quoted at each time step


def simulate_news_flow(
    params: MarketMakingParams | None = None,
    news: NewsFlow | None = None,
    aware: bool = True,
    inventory_skew: bool = True,
    n_paths: int = 1000,
    rng: np.random.Generator | None = None,
) -> NewsFlowResult:
    """Market making when some traders see the news first.

    Quotes: the Avellaneda-Stoikov centre and spread. When ``aware``, each side is widened by
    ``informed_half_spread - 1 / k``, the premium that is optimal without risk aversion.
    Adding it to the inventory term is an approximation when gamma is large.

    At most one event (a fill or a piece of news) happens per time step, so dt must be
    small: ValueError otherwise.

    Args:
        params: Avellaneda-Stoikov parameters. Default: the usual ones with dt = 0.001.
        news: frequency and size of the news.
        aware: whether the maker widens its quotes for informed traders.
        inventory_skew: False quotes around the mid whatever the inventory.
        n_paths: number of simulated sessions.
        rng: random generator, a new unseeded one by default.
    """
    p = params or MarketMakingParams(dt=0.001)
    news = news or NewsFlow()
    if n_paths < 2:
        raise ValueError(f"n_paths must be >= 2, got {n_paths}")
    if (2 * p.arrival_rate + news.rate) * p.dt >= 1:
        raise ValueError("dt is too large: need (2 * arrival_rate + news.rate) * dt < 1")
    rng = rng or np.random.default_rng()
    premium = informed_half_spread(p.k, p.arrival_rate, news) - 1.0 / p.k if aware else 0.0

    mid = np.full(n_paths, p.s0)
    inventory = np.full(n_paths, p.q0, dtype=np.int64)
    cash = np.zeros(n_paths)
    fills = np.zeros(n_paths, dtype=np.int64)
    hits = np.zeros(n_paths, dtype=np.int64)
    half = np.empty(p.n_steps)
    for i in range(p.n_steps):
        left = p.horizon - i * p.dt
        half[i] = optimal_spread(left, p.gamma, p.sigma, p.k) / 2 + premium
        centre = (
            reservation_price(mid, inventory, left, p.gamma, p.sigma) if inventory_skew else mid
        )
        bid, ask = centre - half[i], centre + half[i]
        # A quote beyond the mid is filled at the rate of the mid, not faster.
        p_buy = p.arrival_rate * p.dt * np.exp(-p.k * np.maximum(mid - bid, 0.0))
        p_sell = p.arrival_rate * p.dt * np.exp(-p.k * np.maximum(ask - mid, 0.0))

        # One uniform number decides between: up news, down news, buy, sell, nothing.
        u = rng.random(n_paths)
        half_news = news.rate * p.dt / 2
        up, down = u < half_news, (u >= half_news) & (u < 2 * half_news)
        v = u - 2 * half_news
        jump = news.jump * (up.astype(float) - down)
        informed_buy = up & (ask < mid + news.jump)
        informed_sell = down & (bid > mid - news.jump)
        sells = informed_buy | ((v >= p_buy) & (v < p_buy + p_sell))
        buys = informed_sell | ((v >= 0) & (v < p_buy))

        cash += sells * ask - buys * bid
        inventory += buys.astype(np.int64) - sells
        fills += buys.astype(np.int64) + sells
        hits += informed_buy.astype(np.int64) + informed_sell
        mid = mid + jump + p.sigma * np.sqrt(p.dt) * rng.standard_normal(n_paths)

    total = int(fills.sum())
    return NewsFlowResult(
        pnl=cash + inventory * mid - p.q0 * p.s0,
        final_inventory=inventory,
        n_fills=fills,
        n_informed=hits,
        markout=news.jump * float(hits.sum()) / total if total else float("nan"),
        half_spread=half,
    )
