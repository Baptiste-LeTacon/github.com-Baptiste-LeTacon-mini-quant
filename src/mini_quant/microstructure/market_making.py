"""Market making with inventory risk (Avellaneda & Stoikov, 2008).

A market maker posts a bid and an ask and earns the spread when both are filled.
The danger is inventory: after buying more than selling, it loses if the price
falls. The model quotes around a *reservation price*, shifted against the
inventory, so that the side which reduces the position is filled more often.

Mid price: s follows a random walk of volatility sigma (in price units).
A quote at distance delta from the mid is filled at rate A * exp(-k * delta).
With risk aversion gamma, inventory q and horizon T, the approximate optimum is::

    reservation price = s - q * gamma * sigma^2 * (T - t)
    total spread      = gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)

The benchmark is a "symmetric" maker that uses the same average spread but always
centres it on the mid, whatever its inventory.

Not modelled: adverse selection (fills are independent of future prices), fees,
queue position and latency. Real profits are far lower than simulated ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Strategy = Literal["inventory", "symmetric"]


@dataclass(frozen=True)
class MarketMakingParams:
    """Model parameters. The defaults are those of the paper's simulations.

    Attributes:
        s0: initial mid price.
        horizon: T, end of the trading session.
        sigma: volatility of the mid, in price units per sqrt(time).
        dt: time step.
        gamma: risk aversion.
        k: how fast the fill rate decays with the distance to the mid.
        arrival_rate: A, fill rate of a quote placed at the mid.
        q0: initial inventory.
    """

    s0: float = 100.0
    horizon: float = 1.0
    sigma: float = 2.0
    dt: float = 0.005
    gamma: float = 0.1
    k: float = 1.5
    arrival_rate: float = 140.0
    q0: int = 0

    def __post_init__(self) -> None:
        for name in ("horizon", "dt", "gamma", "k", "arrival_rate"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if not self.sigma >= 0:
            raise ValueError(f"sigma must be >= 0, got {self.sigma}")
        if self.dt > self.horizon:
            raise ValueError("dt must not exceed the horizon")
        if not np.isclose(self.n_steps * self.dt, self.horizon):
            raise ValueError("the horizon must be a whole number of steps dt")

    @property
    def n_steps(self) -> int:
        return round(self.horizon / self.dt)


@dataclass(frozen=True)
class MarketMakingResult:
    """Outcome of many simulated sessions, one array entry per path.

    Attributes:
        strategy: "inventory" or "symmetric".
        pnl: final cash + inventory * mid - initial wealth.
        final_inventory: position left at the end.
        max_abs_inventory: largest absolute position reached.
        inventory_variance: E[q_t^2] - E[q_t]^2 across paths, for each time step
            (length n_steps + 1).
        n_fills: number of quotes filled.
        average_spread: average quoted ask - bid.
        example: ``time``, ``mid``, ``bid``, ``ask`` and ``inventory`` of the first
            path, ready to plot. A quote suspended by the inventory limit is NaN.
    """

    strategy: str
    pnl: np.ndarray
    final_inventory: np.ndarray
    max_abs_inventory: np.ndarray
    inventory_variance: np.ndarray
    n_fills: np.ndarray
    average_spread: float
    example: dict[str, np.ndarray] = field(repr=False)

    @property
    def pnl_mean(self) -> float:
        return float(self.pnl.mean())

    @property
    def pnl_std(self) -> float:
        return float(self.pnl.std(ddof=1))

    @property
    def final_inventory_std(self) -> float:
        return float(self.final_inventory.std(ddof=1))


def reservation_price(
    mid: float | np.ndarray,
    inventory: float | np.ndarray,
    time_left: float,
    gamma: float,
    sigma: float,
) -> float | np.ndarray:
    """Price at which the maker is indifferent to its current inventory.

    Below the mid when long (eager to sell), above it when short.

    Example: mid 100, inventory +5, gamma 0.1, sigma 2, one unit of time left
    gives 100 - 5 * 0.1 * 4 * 1 = 98.
    """
    return mid - inventory * gamma * sigma**2 * time_left


def optimal_spread(time_left: float, gamma: float, sigma: float, k: float) -> float:
    """Total bid-ask spread to quote.

    The first term pays for inventory risk and vanishes at the end of the session.
    The second one is the trade-off between margin and fill rate, and tends to
    2 / k when gamma goes to 0.
    """
    if not (gamma > 0 and k > 0):
        raise ValueError("gamma and k must be > 0")
    # log1p stays accurate when gamma / k is tiny.
    return float(gamma * sigma**2 * time_left + 2.0 / gamma * np.log1p(gamma / k))


def simulate_market_maker(
    params: MarketMakingParams | None = None,
    strategy: Strategy = "inventory",
    n_paths: int = 1000,
    max_inventory: int | None = None,
    rng: np.random.Generator | None = None,
) -> MarketMakingResult:
    """Simulate the maker on ``n_paths`` independent sessions.

    In each step: quote with the information available at t, get filled (at most
    one unit per side) with probability rate * dt, then the mid moves by
    +/- sigma * sqrt(dt), as in the paper. The profit of a fill is measured before
    the move and the inventory then carries the price risk.

    The randomness does not depend on the strategy: two calls with generators of
    the same seed see the same price paths, which makes comparisons sharper.

    Args:
        params: model parameters.
        strategy: "inventory" (Avellaneda-Stoikov) or "symmetric" (constant spread
            centred on the mid, equal to the time average of the optimal one).
        n_paths: number of simulated sessions.
        max_inventory: if given, stop bidding at +max_inventory and stop offering
            at -max_inventory.
        rng: random generator, a new unseeded one by default.
    """
    p = params or MarketMakingParams()
    if strategy not in ("inventory", "symmetric"):
        raise ValueError(f"unknown strategy {strategy!r}")
    if n_paths < 2:
        raise ValueError(f"n_paths must be >= 2, got {n_paths}")
    if max_inventory is not None and max_inventory < max(1, abs(p.q0)):
        raise ValueError("max_inventory must be >= 1 and >= |q0|")
    rng = rng or np.random.default_rng()

    n_steps = p.n_steps
    times = np.arange(n_steps + 1) * p.dt
    spreads = np.array(
        [optimal_spread(p.horizon - t, p.gamma, p.sigma, p.k) for t in times[:n_steps]]
    )
    average_spread = float(spreads.mean())
    if strategy == "symmetric":
        spreads = np.full(n_steps, average_spread)

    mid = np.full(n_paths, p.s0)
    inventory = np.full(n_paths, p.q0, dtype=np.int64)
    cash = np.zeros(n_paths)
    fills = np.zeros(n_paths, dtype=np.int64)
    max_abs = np.abs(inventory)
    variance = np.zeros(n_steps + 1)
    example = {name: np.full(n_steps + 1, np.nan) for name in ("mid", "bid", "ask", "inventory")}
    example["time"] = times
    example["mid"][0], example["inventory"][0] = p.s0, p.q0

    for i in range(n_steps):
        centre: float | np.ndarray = mid
        if strategy == "inventory":
            centre = reservation_price(mid, inventory, p.horizon - times[i], p.gamma, p.sigma)
        bid = centre - spreads[i] / 2.0
        ask = centre + spreads[i] / 2.0

        # Probability of a fill during dt. The clip matters only if a large
        # inventory pushes a quote through the mid, where the rate explodes.
        p_bid = np.minimum(p.arrival_rate * np.exp(-p.k * (mid - bid)) * p.dt, 1.0)
        p_ask = np.minimum(p.arrival_rate * np.exp(-p.k * (ask - mid)) * p.dt, 1.0)
        u = rng.random((2, n_paths))
        buys = u[0] < p_bid
        sells = u[1] < p_ask
        if max_inventory is not None:
            can_buy, can_sell = inventory < max_inventory, inventory > -max_inventory
            buys &= can_buy
            sells &= can_sell
            example["bid"][i] = bid[0] if can_buy[0] else np.nan
            example["ask"][i] = ask[0] if can_sell[0] else np.nan
        else:
            example["bid"][i], example["ask"][i] = bid[0], ask[0]

        cash += sells * ask - buys * bid
        inventory += buys.astype(np.int64) - sells
        fills += buys.astype(np.int64) + sells
        mid = mid + p.sigma * np.sqrt(p.dt) * rng.choice((-1.0, 1.0), size=n_paths)

        np.maximum(max_abs, np.abs(inventory), out=max_abs)
        variance[i + 1] = inventory.var()
        example["mid"][i + 1], example["inventory"][i + 1] = mid[0], inventory[0]

    return MarketMakingResult(
        strategy=strategy,
        pnl=cash + inventory * mid - p.q0 * p.s0,
        final_inventory=inventory,
        max_abs_inventory=max_abs,
        inventory_variance=variance,
        n_fills=fills,
        average_spread=average_spread,
        example=example,
    )


def compare_market_makers(
    params: MarketMakingParams | None = None,
    n_paths: int = 1000,
    max_inventory: int | None = None,
    seed: int = 0,
) -> dict[str, MarketMakingResult]:
    """Run both strategies on the same price paths. Keys: "inventory", "symmetric"."""
    return {
        name: simulate_market_maker(
            params, name, n_paths, max_inventory, rng=np.random.default_rng(seed)
        )
        for name in ("inventory", "symmetric")
    }
