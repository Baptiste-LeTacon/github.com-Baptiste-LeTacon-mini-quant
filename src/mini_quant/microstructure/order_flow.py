"""Random order flow: zero-intelligence traders and Hawkes processes.

Zero-intelligence flow. Traders have no strategy at all: limit orders, market
orders and cancellations arrive as independent Poisson processes. Smith, Farmer,
Gillemot & Krishnamurthy (2003) and Cont, Stoikov & Talreja (2010) showed that
this is enough to produce a realistic spread and depth profile. Rates here::

    limit order, i ticks from the opposite best quote : limit_rate / i ** decay
    market order, per side                            : market_rate
    cancellation, per resting order                   : cancel_rate

Hawkes process (Hawkes, 1971). Real order flow is not Poisson, it is clustered:
an order triggers other orders. Each event raises the intensity, which then
decays exponentially::

    intensity(t) = mu + sum over t_i < t of alpha * exp(-beta * (t - t_i))

    branching ratio n = alpha / beta       (children per event, < 1 if stationary)
    mean intensity    = mu / (1 - n)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from mini_quant.microstructure.order_book import LimitOrderBook, Side

# ------------------------------------------------------- zero-intelligence flow


@dataclass(frozen=True)
class ZeroIntelligenceParams:
    """Poisson rates of the zero-intelligence model (all orders have size 1).

    Attributes:
        limit_rate: limit orders per unit of time, per side, one tick from the
            opposite best quote.
        market_rate: market orders per unit of time, per side.
        cancel_rate: cancellations per unit of time, per resting order.
        n_levels: limit orders land 1 to n_levels ticks from the opposite quote.
        decay: 0 spreads limit orders evenly (Smith et al.); a positive value
            concentrates them near the quotes as a power law (Cont et al.).
    """

    limit_rate: float = 1.0
    market_rate: float = 2.0
    cancel_rate: float = 0.2
    n_levels: int = 10
    decay: float = 0.0

    def __post_init__(self) -> None:
        if not (self.limit_rate > 0 and self.cancel_rate > 0):
            raise ValueError("limit_rate and cancel_rate must be > 0")
        if not self.market_rate >= 0:
            raise ValueError("market_rate must be >= 0")
        if self.n_levels < 1:
            raise ValueError("n_levels must be >= 1")

    @property
    def level_rates(self) -> np.ndarray:
        """Limit order rate at distance 1, ..., n_levels."""
        return self.limit_rate / np.arange(1, self.n_levels + 1, dtype=float) ** self.decay


@dataclass(frozen=True)
class FlowResult:
    """Output of :func:`simulate_zero_intelligence`.

    Attributes:
        quotes: book state on a regular time grid (columns ``best_bid``,
            ``best_ask``, ``mid``, ``spread``, ``microprice``, ``n_orders``).
            NaN when a side is empty.
        trades: one row per trade (columns ``price``, ``sign``), indexed by time.
            The sign is +1 when the taker buys.
        n_limit, n_market, n_cancel: number of events of each type.
        book: final state of the order book.
    """

    quotes: pd.DataFrame
    trades: pd.DataFrame
    n_limit: int
    n_market: int
    n_cancel: int
    book: LimitOrderBook


def simulate_zero_intelligence(
    params: ZeroIntelligenceParams | None = None,
    horizon: float = 1000.0,
    sample_interval: float = 1.0,
    initial_price: int = 10_000,
    rng: np.random.Generator | None = None,
) -> FlowResult:
    """Drive a :class:`LimitOrderBook` with Poisson order flow (Gillespie method).

    With total rate R, the waiting time to the next event is exponential with
    mean 1 / R, and the event is of a given type with probability rate / R.

    The book starts empty: drop the first few multiples of ``1 / cancel_rate``
    before computing statistics.

    Args:
        params: arrival rates.
        horizon: simulated time.
        sample_interval: time step of the recorded quotes. Each sample is the
            state in force at that time, so it never uses a later event.
        initial_price: reference price in ticks before the first quote exists.
        rng: random generator, a new unseeded one by default.
    """
    p = params or ZeroIntelligenceParams()
    if not (horizon > 0 and 0 < sample_interval <= horizon):
        raise ValueError("need 0 < sample_interval <= horizon")
    rng = rng or np.random.default_rng()

    cumulative = np.cumsum(p.level_rates)
    limit_total = 2.0 * float(cumulative[-1])  # both sides
    market_total = 2.0 * p.market_rate

    book = LimitOrderBook()
    # Resting ids in a list, for O(1) uniform draws. A removed id is replaced by
    # the last one, and `slot` remembers where each id is.
    live: list[int] = []
    slot: dict[int, int] = {}

    def forget(order_id: int) -> None:
        i = slot.pop(order_id)
        last = live.pop()
        if last != order_id:
            live[i] = last
            slot[last] = i

    # When a side is empty, its last known quote stays the reference. The buy
    # reference is then always below the sell one, so a limit order never crosses.
    reference = {Side.BUY: initial_price, Side.SELL: initial_price + 1}
    counts = {"limit": 0, "market": 0, "cancel": 0}
    trades: list[tuple[float, int, int]] = []
    grid = np.arange(0.0, horizon + 1e-9 * sample_interval, sample_interval)
    samples: list[tuple[float, float, float, float, float, int]] = []

    def snapshot() -> tuple[float, float, float, float, float, int]:
        bid, ask = book.best_bid, book.best_ask
        return (
            math.nan if bid is None else float(bid),
            math.nan if ask is None else float(ask),
            book.mid,
            book.spread,
            book.microprice,
            len(book),
        )

    t = 0.0
    while True:
        total = limit_total + market_total + p.cancel_rate * len(live)
        t += rng.exponential(1.0 / total)
        # Record every grid point passed while waiting, before the new event.
        while len(samples) < len(grid) and grid[len(samples)] < t:
            samples.append(snapshot())
        if t > horizon:
            break

        u = rng.random() * total
        if u < limit_total + market_total:
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            if u < limit_total:
                counts["limit"] += 1
                draw = rng.random() * cumulative[-1]
                distance = 1 + int(np.searchsorted(cumulative, draw, side="right"))
                # At least one tick away from the opposite quote: never crosses.
                price = reference[Side(-side)] - side * distance
                order_id = book.limit(side, price, 1).order_id
                slot[order_id] = len(live)
                live.append(order_id)
            else:
                counts["market"] += 1
                for trade in book.market(side, 1).trades:
                    trades.append((t, trade.price, int(side)))
                    forget(trade.maker_id)
        else:
            counts["cancel"] += 1
            order_id = live[int(rng.integers(len(live)))]
            book.cancel(order_id)
            forget(order_id)

        bid, ask = book.best_bid, book.best_ask
        if bid is not None:
            reference[Side.BUY] = bid
        if ask is not None:
            reference[Side.SELL] = ask

    columns = ["best_bid", "best_ask", "mid", "spread", "microprice", "n_orders"]
    trade_frame = pd.DataFrame(trades, columns=["time", "price", "sign"]).set_index("time")
    return FlowResult(
        quotes=pd.DataFrame(samples, columns=columns, index=pd.Index(grid, name="time")),
        trades=trade_frame,
        n_limit=counts["limit"],
        n_market=counts["market"],
        n_cancel=counts["cancel"],
        book=book,
    )


# -------------------------------------------------------------- Hawkes process


@dataclass(frozen=True)
class HawkesParams:
    """Parameters of a stationary Hawkes process with an exponential kernel.

    Attributes:
        mu: baseline intensity, events that come from outside (news).
        alpha: jump of the intensity after each event.
        beta: decay speed of that jump.
    """

    mu: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if not (self.mu > 0 and self.alpha >= 0 and self.beta > 0):
            raise ValueError("need mu > 0, alpha >= 0 and beta > 0")
        if self.alpha >= self.beta:
            raise ValueError("need alpha < beta: otherwise each event triggers one or more others")

    @property
    def branching_ratio(self) -> float:
        """alpha / beta: the average number of events directly triggered by one event."""
        return self.alpha / self.beta

    @property
    def mean_intensity(self) -> float:
        """Long-run number of events per unit of time, mu / (1 - branching_ratio)."""
        return self.mu / (1.0 - self.branching_ratio)

    def expected_count(self, horizon: float) -> float:
        """Exact mean number of events in [0, horizon], starting with no history.

        The expected intensity starts at mu and relaxes to its long-run mean m::

            E[intensity(t)] = m + (mu - m) * exp(-(beta - alpha) * t)

        and the count is its integral.
        """
        m = self.mean_intensity
        rate = self.beta - self.alpha
        return m * horizon + (self.mu - m) * -math.expm1(-rate * horizon) / rate


@dataclass(frozen=True)
class HawkesFit:
    """Maximum-likelihood estimate returned by :func:`fit_hawkes`."""

    params: HawkesParams
    log_likelihood: float
    n_events: int
    converged: bool


def simulate_hawkes(
    params: HawkesParams, horizon: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Event times in [0, horizon], by thinning (Ogata, 1981).

    Between events the intensity only decreases, so its current value is an upper
    bound. Draw the next candidate at that constant rate, then keep it with
    probability intensity(candidate) / bound.
    """
    if not horizon > 0:
        raise ValueError(f"horizon must be > 0, got {horizon}")
    rng = rng or np.random.default_rng()
    events: list[float] = []
    t = 0.0
    excitation = 0.0  # intensity above the baseline mu
    while True:
        bound = params.mu + excitation
        wait = rng.exponential(1.0 / bound)
        t += wait
        if t > horizon:
            return np.array(events)
        # Markov property of the exponential kernel: decaying one number is
        # enough, there is no need to sum over all past events.
        excitation *= math.exp(-params.beta * wait)
        if rng.random() * bound <= params.mu + excitation:
            events.append(t)
            excitation += params.alpha


def _check_events(events: np.ndarray, horizon: float) -> np.ndarray:
    t = np.asarray(events, dtype=float)
    if t.ndim != 1:
        raise ValueError("events must be a 1-D array of times")
    if len(t) and not (t[0] >= 0 and t[-1] <= horizon and np.all(np.diff(t) >= 0)):
        raise ValueError("events must be sorted and inside [0, horizon]")
    return t


def _excitation(t: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Decayed count of past events A_i, and minus its derivative in beta, in O(n).

    A_i = sum over j < i of exp(-beta * (t_i - t_j)) looks quadratic, but it obeys
    A_i = exp(-beta * (t_i - t_{i-1})) * (1 + A_{i-1}).
    """
    gaps = np.diff(t)
    a_values, b_values = [0.0], [0.0]
    a = b = 0.0
    for gap, decay in zip(gaps.tolist(), np.exp(-beta * gaps).tolist(), strict=True):
        b = decay * (b + gap * (1.0 + a))
        a = decay * (1.0 + a)
        a_values.append(a)
        b_values.append(b)
    n = len(t)
    return np.array(a_values[:n]), np.array(b_values[:n])


def _loglik_and_gradient(
    mu: float, alpha: float, beta: float, t: np.ndarray, horizon: float
) -> tuple[float, np.ndarray]:
    a, b = _excitation(t, beta)
    intensity = mu + alpha * a
    age = horizon - t
    decay = np.exp(-beta * age)
    integral = np.sum(1.0 - decay)  # times alpha / beta: triggered part of the compensator
    value = np.sum(np.log(intensity)) - mu * horizon - alpha / beta * integral
    gradient = np.array(
        [
            np.sum(1.0 / intensity) - horizon,
            np.sum(a / intensity) - integral / beta,
            -alpha * np.sum(b / intensity)
            + alpha / beta**2 * integral
            - alpha / beta * np.sum(age * decay),
        ]
    )
    return float(value), gradient


def hawkes_log_likelihood(params: HawkesParams, events: np.ndarray, horizon: float) -> float:
    """Log-likelihood of event times observed on [0, horizon] (Ozaki, 1979).

    Formula::

        log L = sum_i log(intensity(t_i)) - integral from 0 to horizon of intensity(t) dt
    """
    t = _check_events(events, horizon)
    return _loglik_and_gradient(params.mu, params.alpha, params.beta, t, horizon)[0]


def hawkes_residuals(params: HawkesParams, events: np.ndarray) -> np.ndarray:
    """Integrated intensity between consecutive events (Ogata, 1988).

    If the model is right, these are independent exponential variables of mean 1
    (time-rescaling theorem). It is the standard goodness-of-fit check.
    """
    t = np.asarray(events, dtype=float)
    t = _check_events(t, t[-1] if t.ndim == 1 and len(t) else 0.0)
    a, _ = _excitation(t, params.beta)
    compensator = params.mu * t + params.branching_ratio * (np.arange(len(t)) - a)
    return np.diff(compensator, prepend=0.0)


def fit_hawkes(events: np.ndarray, horizon: float) -> HawkesFit:
    """Fit mu, alpha and beta by maximum likelihood.

    Each likelihood evaluation is O(n) thanks to the exponential kernel, and the
    gradient is analytic. The search runs on (log mu, logit n, log beta), which
    keeps every trial point valid and stationary. The likelihood is not concave
    in beta, so three starting points are tried and the best one is kept.

    On data with no clustering beta is not identified, and the estimated n is noisy
    rather than exactly 0. Compare the likelihood with the Poisson one,
    ``N * ln(N / horizon) - N`` for N events, before concluding that there is any.

    Raises:
        ValueError: with fewer than 10 events, or unsorted or out-of-range times.
    """
    if not horizon > 0:
        raise ValueError(f"horizon must be > 0, got {horizon}")
    t = _check_events(events, horizon)
    if len(t) < 10:
        raise ValueError(f"need at least 10 events to fit 3 parameters, got {len(t)}")
    rate = len(t) / horizon

    def unpack(theta: np.ndarray) -> tuple[float, float, float]:
        mu, beta = math.exp(theta[0]), math.exp(theta[2])
        return mu, 1.0 / (1.0 + math.exp(-theta[1])), beta

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        mu, n, beta = unpack(theta)
        value, (d_mu, d_alpha, d_beta) = _loglik_and_gradient(mu, n * beta, beta, t, horizon)
        # Chain rule, with alpha = n * beta and dn / dlogit = n * (1 - n).
        gradient = np.array(
            [d_mu * mu, d_alpha * beta * n * (1.0 - n), (d_beta + d_alpha * n) * beta]
        )
        # Per event, so that the optimiser's tolerances do not depend on n.
        return -value / len(t), -gradient / len(t)

    # Search range: baseline from 0.01% to 10x the observed rate, n in (1e-6, 1 - 1e-6),
    # and a memory between 1/1000 and 1000 times the average gap.
    bounds = [
        (math.log(rate * 1e-4), math.log(rate * 10)),
        (-14.0, 14.0),
        (math.log(rate * 1e-3), math.log(rate * 1e3)),
    ]
    runs = [
        minimize(
            objective,
            x0=np.array([math.log(0.5 * rate), 0.0, math.log(speed * rate)]),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
        for speed in (0.3, 3.0, 30.0)
    ]
    best = min(runs, key=lambda run: run.fun)
    mu, n, beta = unpack(best.x)
    return HawkesFit(
        params=HawkesParams(mu=mu, alpha=n * beta, beta=beta),
        log_likelihood=float(-best.fun * len(t)),
        n_events=len(t),
        converged=bool(best.success),
    )
