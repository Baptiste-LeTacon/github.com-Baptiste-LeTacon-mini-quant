"""Optimal execution of a large order (Almgren & Chriss, 2000).

Selling X shares at once moves the price against you. Selling slowly exposes you
to price risk. The model finds the best compromise. Over N intervals of length
tau, selling n_k shares in interval k and holding x_k afterwards::

    mid price       : S_k = S_{k-1} + sigma * sqrt(tau) * noise_k - gamma * n_k
    price received  : S_{k-1} - epsilon - (eta / tau) * n_k
    shortfall       : X * S_0 - total cash received

    E = gamma * X^2 / 2 + epsilon * X + (eta_tilde / tau) * sum n_k^2
    V = sigma^2 * tau * sum x_k^2             with eta_tilde = eta - gamma * tau / 2

Minimising E + lambda * V gives a trajectory in closed form::

    x_j = X * sinh(kappa * (T - t_j)) / sinh(kappa * T)
    (2 / tau^2) * (cosh(kappa * tau) - 1) = lambda * sigma^2 / eta_tilde

With no risk aversion (lambda = 0) it is a straight line: equal slices, or TWAP.
The formulas describe a sale; a purchase is the mirror image with the same cost.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionParams:
    """Order and market parameters. Any time unit works if used consistently.

    Attributes:
        shares: X, quantity to sell.
        horizon: T, time allowed.
        n_intervals: N, number of slices.
        sigma: volatility in price units per sqrt(time), not in percent.
        eta: temporary impact. Trading v shares per unit of time costs eta * v per share.
        gamma: permanent impact, price move per share sold.
        epsilon: fixed cost per share, typically half the spread plus fees.
        s0: initial price. It has no effect on the shortfall in this model.
    """

    shares: float = 1_000_000.0
    horizon: float = 5.0
    n_intervals: int = 5
    sigma: float = 0.95
    eta: float = 2.5e-6
    gamma: float = 2.5e-7
    epsilon: float = 0.0625
    s0: float = 50.0

    def __post_init__(self) -> None:
        for name in ("shares", "horizon", "eta", "s0"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        for name in ("sigma", "gamma", "epsilon"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.n_intervals < 1:
            raise ValueError("n_intervals must be >= 1")
        if self.eta_tilde <= 0:
            raise ValueError("need eta > gamma * tau / 2: use more intervals or a larger eta")

    @property
    def tau(self) -> float:
        """Length of one interval."""
        return self.horizon / self.n_intervals

    @property
    def eta_tilde(self) -> float:
        """Temporary impact corrected for the discrete time step."""
        return self.eta - self.gamma * self.tau / 2.0


@dataclass(frozen=True)
class ExecutionSchedule:
    """A trajectory with its cost statistics.

    Attributes:
        times: t_0, ..., t_N.
        holdings: shares still held at each time, from X down to 0.
        trades: shares sold in each of the N intervals.
        expected_cost: E, expected shortfall in currency.
        variance: V, variance of the shortfall.
        params: the inputs.
    """

    times: np.ndarray
    holdings: np.ndarray
    trades: np.ndarray
    expected_cost: float
    variance: float
    params: ExecutionParams


@dataclass(frozen=True)
class ShortfallSimulation:
    """Monte Carlo shortfalls, with the standard error of their mean."""

    costs: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.costs.mean())

    @property
    def variance(self) -> float:
        return float(self.costs.var(ddof=1))

    @property
    def standard_error(self) -> float:
        return float(np.sqrt(self.variance / len(self.costs)))


def evaluate_schedule(
    params: ExecutionParams, trades: Sequence[float] | np.ndarray
) -> ExecutionSchedule:
    """Expected cost and variance of any schedule, optimal or not.

    Args:
        params: order and market parameters.
        trades: shares sold in each interval. They must add up to ``params.shares``.
    """
    n = np.asarray(trades, dtype=float)
    if n.shape != (params.n_intervals,):
        raise ValueError(f"expected {params.n_intervals} trades, got shape {n.shape}")
    if not np.isclose(n.sum(), params.shares, rtol=1e-9):
        raise ValueError("trades must add up to params.shares")

    holdings = np.concatenate(([params.shares], params.shares - np.cumsum(n)))
    holdings[-1] = 0.0  # remove the rounding error of the cumulative sum
    expected = (
        0.5 * params.gamma * params.shares**2
        # |n|: the half-spread is also paid if a schedule buys back some shares.
        + params.epsilon * np.abs(n).sum()
        + params.eta_tilde / params.tau * np.sum(n**2)
    )
    variance = params.sigma**2 * params.tau * np.sum(holdings[1:] ** 2)
    return ExecutionSchedule(
        times=np.linspace(0.0, params.horizon, params.n_intervals + 1),
        holdings=holdings,
        trades=n,
        expected_cost=float(expected),
        variance=float(variance),
        params=params,
    )


def twap_schedule(params: ExecutionParams) -> ExecutionSchedule:
    """Equal slices (time-weighted average price): the lowest expected cost."""
    return evaluate_schedule(
        params, np.full(params.n_intervals, params.shares / params.n_intervals)
    )


def urgency(params: ExecutionParams, risk_aversion: float) -> float:
    """kappa, the decay rate of the optimal trajectory.

    1 / kappa is the natural time scale of the trade: after that time, about 63%
    of the order is done if the horizon is long.
    """
    if not (risk_aversion >= 0 and np.isfinite(risk_aversion)):
        raise ValueError(f"risk_aversion must be finite and >= 0, got {risk_aversion}")
    kappa_tilde = np.sqrt(risk_aversion * params.sigma**2 / params.eta_tilde)
    # Same as arccosh(1 + (kappa_tilde * tau)^2 / 2) / tau, because
    # cosh(x) - 1 = 2 * sinh(x / 2)^2, but accurate when the argument is tiny.
    return float(2.0 / params.tau * np.arcsinh(kappa_tilde * params.tau / 2.0))


def optimal_schedule(params: ExecutionParams, risk_aversion: float) -> ExecutionSchedule:
    """Trajectory that minimises E + risk_aversion * V.

    Args:
        params: order and market parameters.
        risk_aversion: lambda, in 1 / currency. 0 gives TWAP, a large value sells
            almost everything in the first interval.
    """
    kappa = urgency(params, risk_aversion)
    if kappa * params.horizon < 1e-8:
        return twap_schedule(params)  # limit of the ratio below, which becomes 0 / 0

    # sinh(a) / sinh(b) written with decaying exponentials: sinh alone overflows
    # when kappa * T exceeds about 700.
    time_left = params.horizon - np.linspace(0.0, params.horizon, params.n_intervals + 1)
    ratio = (
        np.exp(kappa * (time_left - params.horizon))
        * np.expm1(-2.0 * kappa * time_left)
        / np.expm1(-2.0 * kappa * params.horizon)
    )
    return evaluate_schedule(params, -np.diff(params.shares * ratio))


def efficient_frontier(
    params: ExecutionParams, risk_aversions: Sequence[float] | np.ndarray
) -> pd.DataFrame:
    """Expected cost and risk of the optimal schedule for each risk aversion.

    As in portfolio theory, each point has the lowest expected cost for its level
    of risk. TWAP is the cheapest and riskiest end of the curve.

    Returns:
        DataFrame indexed by ``risk_aversion``, with columns ``expected_cost``,
        ``std`` (both in currency) and ``kappa``.
    """
    rows = []
    for risk_aversion in risk_aversions:
        schedule = optimal_schedule(params, risk_aversion)
        rows.append(
            {
                "risk_aversion": float(risk_aversion),
                "expected_cost": schedule.expected_cost,
                "std": np.sqrt(schedule.variance),
                "kappa": urgency(params, risk_aversion),
            }
        )
    columns = ["risk_aversion", "expected_cost", "std", "kappa"]
    return pd.DataFrame(rows, columns=columns).set_index("risk_aversion")


def simulate_shortfall(
    schedule: ExecutionSchedule,
    n_paths: int = 10_000,
    rng: np.random.Generator | None = None,
) -> ShortfallSimulation:
    """Execute a schedule on random price paths and record the shortfalls.

    This replays the price dynamics step by step and never uses the formulas for
    E and V, so it is an independent check of them.
    """
    if n_paths < 2:
        raise ValueError(f"n_paths must be >= 2, got {n_paths}")
    rng = rng or np.random.default_rng()
    p = schedule.params
    price = np.full(n_paths, p.s0)
    cash = np.zeros(n_paths)
    for n in schedule.trades:
        # The slice trades at the price before its own permanent impact.
        cash += n * (price - p.eta * n / p.tau) - p.epsilon * abs(n)
        price = price + p.sigma * np.sqrt(p.tau) * rng.standard_normal(n_paths) - p.gamma * n
    return ShortfallSimulation(costs=p.shares * p.s0 - cash)
