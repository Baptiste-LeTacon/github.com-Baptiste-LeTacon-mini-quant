"""Vectorised target weights of the event-driven strategies.

Each function returns the frame of weights that the matching ``Strategy`` class
would produce day by day, warm-up included, so that::

    run_weights(prices, ma_crossover_weights(prices, 20, 100))
    Backtester(prices, MACrossover(20, 100)).run()

give the same backtest.

Both strategies compare two floating-point numbers. When these are equal up to
rounding (e.g. an asset whose price does not move), the answer depends on the
order of the additions, and a fast formula may disagree with the slow one. Those
rare days are detected and handed to the original formula.

Pairs trading is not here: its run time is dominated by the Engle-Granger tests,
which vectorisation would not remove.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mini_quant.strategies.ma_crossover import MACrossover
from mini_quant.strategies.mean_reversion import ZScoreMeanReversion, zscore_step


def _values(prices: pd.DataFrame) -> np.ndarray:
    px = prices.to_numpy(dtype=float)
    if not (np.isfinite(px).all() and (px > 0).all()):
        raise ValueError("prices must be finite and strictly positive")
    return px


def ma_crossover_weights(
    prices: pd.DataFrame, fast: int = 20, slow: int = 100, allow_short: bool = False
) -> pd.DataFrame:
    """Weights of ``MACrossover``: +1/N when the fast average is above the slow one.

    Averages come from cumulative sums, so the cost does not depend on the window::

        C_t = p_0 + ... + p_t,    MA_t(n) = (C_t - C_{t-n}) / n
    """
    strategy = MACrossover(fast, slow, allow_short)  # also validates the parameters
    px = _values(prices)
    n_days, n_assets = px.shape
    out = np.zeros((n_days, n_assets))
    if n_days >= slow:
        # A leading row of zeros makes C_{t-n} available for the first window.
        total = np.vstack([np.zeros(n_assets), np.cumsum(px, axis=0)])
        fast_ma = (total[slow:] - total[slow - fast : n_days + 1 - fast]) / fast
        slow_ma = (total[slow:] - total[: n_days + 1 - slow]) / slow
        gap = fast_ma - slow_ma
        out[slow - 1 :] = np.where(gap > 0, 1.0, -1.0 if allow_short else 0.0) / n_assets

        # Worst-case rounding error of a sum of n_days terms, with a safety factor.
        noise = 8 * n_days * np.finfo(float).eps * total[slow:] / fast
        for k in np.flatnonzero((np.abs(gap) <= noise).any(axis=1)):
            t = k + slow - 1
            out[t] = strategy.target_positions(prices.iloc[k : t + 1]).to_numpy()
    return pd.DataFrame(out, index=prices.index, columns=prices.columns)


def rolling_zscore(
    prices: pd.DataFrame, lookback: int, thresholds: tuple[float, ...] = ()
) -> np.ndarray:
    """(price - rolling mean) / rolling std, NaN during warm-up or when std is 0.

    Days on which z is within rounding error of one of ``+/- thresholds``, or the
    window is almost constant, are recomputed with the formula of
    ``ZScoreMeanReversion``.
    """
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    px = _values(prices)
    z = np.full(px.shape, np.nan)
    if len(px) < lookback:
        return z

    # Explicit windows rather than running sums: a variance obtained by subtracting
    # two large sums loses most of its digits.
    windows = np.lib.stride_tricks.sliding_window_view(px, lookback, axis=0)
    mean = windows.mean(axis=2)
    std = windows.std(axis=2, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        body = (px[lookback - 1 :] - mean) / std

    # Rounding error of z is about eps * price / std.
    unsure = std <= 1e-9 * mean
    levels = {sign * abs(level) for level in thresholds for sign in (1.0, -1.0)}
    for level in levels:
        unsure |= np.abs(body - level) <= 1e-13 * mean / np.maximum(std, 1e-300) + 1e-12
    for k in np.flatnonzero(unsure.any(axis=1)):
        window = prices.iloc[k : k + lookback]
        exact_std = window.std(ddof=1).replace(0.0, np.nan)
        body[k] = ((window.iloc[-1] - window.mean()) / exact_std).to_numpy(dtype=float)
    z[lookback - 1 :] = body
    return z


def zscore_weights(
    prices: pd.DataFrame, lookback: int = 20, entry_z: float = 2.0, exit_z: float = 0.5
) -> pd.DataFrame:
    """Weights of ``ZScoreMeanReversion``, starting flat on the first row.

    The z-scores are vectorised, but the position depends on yesterday's position
    (entry and exit thresholds differ), so that part stays a loop over days that
    updates all assets together, with the strategy's own ``zscore_step``.
    """
    ZScoreMeanReversion(lookback, entry_z, exit_z)  # validates the parameters
    z = rolling_zscore(prices, lookback, thresholds=(entry_z, exit_z))
    n_days, n_assets = z.shape
    out = np.zeros((n_days, n_assets))
    state = np.zeros(n_assets)
    for t in range(lookback - 1, n_days):
        state = zscore_step(state, z[t], entry_z, exit_z)
        out[t] = state
    return pd.DataFrame(out / n_assets, index=prices.index, columns=prices.columns)
