"""Pairs trading: trade the spread of two cointegrated assets.

Idea: two related assets (e.g. two country ETFs driven by commodities) can each
wander randomly, while a combination of them stays stable. In log prices:

    log(y) = alpha + beta * log(x) + spread

If the spread is stationary (it keeps coming back to its mean), the two series
are *cointegrated*. We estimate beta (the hedge ratio) by OLS regression, check
cointegration with the Engle-Granger test, then trade the z-score of the spread:

* spread too high (z > entry_z): y is expensive vs x, so short y and buy beta of x;
* spread too low (z < -entry_z): the opposite;
* close when |z| < exit_z.

The position is market-neutral: we are long one asset and short the other, so a
general market move mostly cancels out. Beta and the test are re-estimated every
`recalibrate` days on the last `formation` days only, never on future data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from mini_quant.strategies.base import Strategy
from mini_quant.strategies.mean_reversion import zscore_step


def hedge_ratio(log_y: np.ndarray, log_x: np.ndarray) -> tuple[float, float]:
    """OLS fit of log_y = alpha + beta * log_x. Returns (alpha, beta)."""
    beta, alpha = np.polyfit(log_x, log_y, deg=1)
    return float(alpha), float(beta)


class PairsTrading(Strategy):
    def __init__(
        self,
        y: str,
        x: str,
        lookback: int = 60,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        formation: int = 252,
        recalibrate: int = 21,
        max_pvalue: float = 0.05,
    ):
        if not 0 <= exit_z < entry_z:
            raise ValueError("need 0 <= exit_z < entry_z")
        if lookback > formation:
            raise ValueError("lookback must not exceed formation")
        self.y = y
        self.x = x
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.formation = formation
        self.recalibrate = recalibrate
        self.max_pvalue = max_pvalue
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros(1)
        self._fitted_at: int | None = None
        self.alpha = np.nan
        self.beta = np.nan
        self.pvalue = np.nan

    def _fit(self, log_y: np.ndarray, log_x: np.ndarray, n: int) -> None:
        self.alpha, self.beta = hedge_ratio(log_y, log_x)
        # Engle-Granger test: H0 = "no cointegration". A small p-value rejects H0.
        self.pvalue = float(coint(log_y, log_x)[1])
        self._fitted_at = n

    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        weights = pd.Series(0.0, index=history.columns)
        n = len(history)
        if n < self.formation:
            return weights

        window = np.log(history[[self.y, self.x]].iloc[-self.formation :].to_numpy())
        log_y, log_x = window[:, 0], window[:, 1]
        if self._fitted_at is None or n - self._fitted_at >= self.recalibrate:
            self._fit(log_y, log_x, n)

        # Not (or no longer) cointegrated, or a hedge ratio with the wrong sign:
        # the spread has no reason to revert, so we stay out.
        if not (self.pvalue < self.max_pvalue and self.beta > 0):
            self._state[:] = 0.0
            return weights

        spread = log_y[-self.lookback :] - self.beta * log_x[-self.lookback :]
        std = spread.std(ddof=1)
        z = np.array([(spread[-1] - spread.mean()) / std if std > 0 else np.nan])
        self._state = zscore_step(self._state, z, self.entry_z, self.exit_z)

        # +1 = long the spread: long y, short beta units of x. We scale so that the
        # gross exposure |w_y| + |w_x| is 100% of equity.
        side = self._state[0]
        gross = 1.0 + abs(self.beta)
        weights[self.y] = side / gross
        weights[self.x] = -side * self.beta / gross
        return weights
