"""Forward price and discount factor implied by put-call parity.

Buying a call and selling a put with the same strike is the same as agreeing to buy
the asset at K on expiry (Stoll, 1969). For European options, whatever the model::

    C - P = D * (F - K)

so across strikes C - P is a straight line: its slope is -D and it crosses zero at F.
Reading the forward from the options themselves avoids guessing the dividend and the
financing rate, a wrong guess that would show up as a fake gap between the implied
volatilities of calls and puts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import theilslopes


@dataclass(frozen=True)
class ParityFit:
    """Result of ``implied_forward``.

    Attributes:
        forward: implied forward price F.
        discount: implied (or supplied) discount factor D.
        n_strikes: number of strikes used.
        residual: median absolute deviation from parity, in price units. Compare it with
            the bid-ask spread: a much larger value means stale or early-exercise quotes.
    """

    forward: float
    discount: float
    n_strikes: int
    residual: float

    def rate(self, maturity: float) -> float:
        """Continuously compounded rate: -ln(D) / T."""
        if maturity <= 0:
            raise ValueError("maturity must be strictly positive")
        return float(-np.log(self.discount) / maturity)


def implied_forward(
    strike: ArrayLike,
    call: ArrayLike,
    put: ArrayLike,
    max_moneyness: float = 0.05,
    min_strikes: int = 5,
    discount: float | None = None,
) -> ParityFit:
    """Fit C - P = D * (F - K) for ONE expiry, near the money.

    The line is fitted with the Theil-Sen estimator (Theil, 1950; Sen, 1968): the slope is
    the median of the slopes between all pairs of strikes. Unlike least squares it ignores
    a minority (up to about 29%) of bad quotes, which option chains always contain.

    The forward is well determined. The discount factor is not: it is a *slope*, so an
    error of 0.05 in prices over a 60-dollar range of strikes is already about 0.1% on D,
    i.e. 1% on the rate of a one-month option. Pass ``discount`` when a rate is known.

    Listed options on stocks and ETFs (SPY included) are American, for which parity is
    only an inequality. Close to the money the early-exercise premium is small but not zero,
    so treat the result as an approximation there.

    Args:
        strike: strikes, in any order.
        call: call mid price at each strike.
        put: put mid price at each strike. Rows with a NaN are dropped.
        max_moneyness: keep strikes within this fraction of the at-the-money strike
            (0.05 = +/- 5%). The at-the-money strike is where call and put cost the same.
        min_strikes: if the window holds fewer strikes, use the closest ones instead.
        discount: known discount factor. If given only the forward is estimated.

    Raises:
        ValueError: on mismatched inputs, fewer than two usable distinct strikes (one if
            ``discount`` is given), or a fitted discount factor or forward that is not positive.
    """
    k, c, p = (np.asarray(a, dtype=float).ravel() for a in (strike, call, put))
    if not len(k) == len(c) == len(p):
        raise ValueError("strike, call and put must have the same length")
    if max_moneyness <= 0 or min_strikes < 2:
        raise ValueError("max_moneyness must be positive and min_strikes at least 2")
    if discount is not None and discount <= 0:
        raise ValueError("discount must be strictly positive")
    valid = np.isfinite(k) & np.isfinite(c) & np.isfinite(p) & (k > 0)
    k, y = k[valid], (c - p)[valid]
    if len(np.unique(k)) < (2 if discount is None else 1):
        raise ValueError("not enough strikes with both a call and a put price")

    # One corrupted quote can have C - P close to 0 far from the money. Parity says
    # K + (C - P) is about F at every strike (as D is about 1), so its median is a safe centre.
    centre = float(np.median(k + y))
    distance = np.abs(k - centre)
    near = distance <= max_moneyness * centre
    if near.sum() < min_strikes:
        near = np.zeros(len(k), dtype=bool)
        near[np.argsort(distance, kind="stable")[:min_strikes]] = True
    k, y = k[near], y[near]

    if discount is None:
        if len(np.unique(k)) < 2:
            raise ValueError("not enough distinct strikes near the money")
        discount = -float(theilslopes(y, k)[0])
        if not discount > 0:
            raise ValueError("C - P does not decrease with the strike: quotes violate parity")
    # Given D, every strike is its own estimate of the forward: F = K + (C - P) / D.
    forward = float(np.median(k + y / discount))
    if not forward > 0:
        raise ValueError("implied forward is not positive: quotes violate parity")
    residual = float(np.median(np.abs(y - discount * (forward - k))))
    return ParityFit(forward, float(discount), len(k), residual)
