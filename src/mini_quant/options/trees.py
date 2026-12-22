"""Binomial tree pricing of European and American options.

Cox, Ross & Rubinstein (1979) replace the continuous price by a grid where each
step of length dt multiplies it by u or d::

    u = exp(sigma * sqrt(dt))      d = 1 / u
    p = (exp((r - q) * dt) - d) / (u - d)        (risk-neutral up probability)

The option is worth its payoff at expiry, and one step earlier it is worth the
discounted expected value of its two children. An American option can also be
exercised at every node, so there we keep the better of the two::

    V = max(payoff, exp(-r * dt) * (p * V_up + (1 - p) * V_down))

The error of the European price shrinks like 1 / steps, with an odd-even zigzag.
"""

from __future__ import annotations

import numpy as np

from .black_scholes import option_sign


def binomial_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: float,
    dividend_yield: float = 0.0,
    kind: str = "call",
    american: bool = False,
    steps: int = 1000,
) -> float:
    """Option price on a Cox-Ross-Rubinstein tree.

    Example: the put S = 36, K = 40, T = 1, r = 6%, sigma = 20% is worth 3.844 if
    European and about 4.487 if American: early exercise is worth 0.64.

    Args:
        spot: current asset price.
        strike: strike price.
        maturity: time to expiry in years.
        rate: continuously compounded risk-free rate per year.
        sigma: annual volatility.
        dividend_yield: continuously compounded dividend yield per year.
        kind: "call" or "put".
        american: allow exercise at every step (True) or only at expiry (False).
        steps: number of time steps. Cost grows with its square.

    Raises:
        ValueError: on non-positive inputs, or when the step is too coarse for the
            up probability to lie in (0, 1), which would create arbitrage in the tree.
    """
    if min(spot, strike, maturity, sigma) <= 0:
        raise ValueError("spot, strike, maturity and sigma must be strictly positive")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    sign = float(option_sign(kind))

    dt = maturity / steps
    up = np.exp(sigma * np.sqrt(dt))
    down = 1.0 / up
    prob_up = (np.exp((rate - dividend_yield) * dt) - down) / (up - down)
    if not 0.0 < prob_up < 1.0:
        raise ValueError("up probability outside (0, 1): increase steps (drift too large per step)")

    # Every node of the tree is spot * up^j with j between -steps and +steps. Layer n
    # uses j = -n, -n+2, ..., n, i.e. a slice with stride 2 of this single array.
    payoff = np.maximum(
        sign * (spot * np.exp(sigma * np.sqrt(dt) * np.arange(-steps, steps + 1)) - strike), 0.0
    )
    discount = np.exp(-rate * dt)
    weight_up, weight_down = discount * prob_up, discount * (1.0 - prob_up)

    values = payoff[::2]
    for n in range(steps - 1, -1, -1):
        # A whole layer at once: node i has children i (down) and i + 1 (up) in layer n + 1.
        values = weight_up * values[1:] + weight_down * values[:-1]
        if american:
            values = np.maximum(values, payoff[steps - n : steps + n + 1 : 2])
    return float(values[0])
