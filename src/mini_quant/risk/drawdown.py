"""Drawdown analysis: how deep, how long, and is the return worth the pain?

Volatility treats gains and losses alike and ignores their order. Drawdowns measure what
an investor actually lives through: how far below the last peak, and for how long.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mini_quant.metrics import TRADING_DAYS, cagr, max_drawdown


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Fraction below the running peak at each date: 0 at a peak, -0.25 when 25% below."""
    e = _clean(equity)
    return e / e.cummax() - 1.0


def drawdown_table(equity: pd.Series, top: int | None = None) -> pd.DataFrame:
    """One row per drawdown, deepest first.

    A drawdown starts at a peak, the last date at the running maximum, and ends on the first
    date when the equity is back at that level.

    Example: equity [100, 120, 90, 130] has one drawdown: peak at 120, trough at 90,
    recovered at 130, depth -0.25, length 2 bars.

    Args:
        equity: portfolio value over time, strictly positive.
        top: keep only the ``top`` deepest drawdowns.

    Returns:
        Columns:

        - ``peak``, ``trough``, ``recovery``: index labels (dates). ``recovery`` is missing
          if the equity is still under water at the end.
        - ``depth``: trough / peak - 1, as a negative fraction like ``max_drawdown``.
        - ``length``: bars from peak to recovery, or to the last bar if not recovered.
        - ``to_trough``: bars from peak to trough.
    """
    if top is not None and top < 1:
        raise ValueError("top must be at least 1")
    depth = drawdown_series(equity)
    index, values = depth.index, depth.to_numpy()

    # Pad with "not under water" on both sides, so that each episode has a start and an end.
    under = np.concatenate([[False], values < 0, [False]])
    change = np.diff(under.astype(int))
    starts = np.flatnonzero(change == 1)  # first bar under water
    ends = np.flatnonzero(change == -1)  # first bar back at the peak, or len(values)

    rows = []
    for start, end in zip(starts, ends, strict=True):
        trough = start + int(np.argmin(values[start:end]))
        recovered = end < len(values)
        rows.append(
            {
                "peak": index[start - 1],
                "trough": index[trough],
                "recovery": index[end] if recovered else None,
                "depth": values[trough],
                "length": (end if recovered else len(values) - 1) - (start - 1),
                "to_trough": trough - (start - 1),
            }
        )
    columns = ["peak", "trough", "recovery", "depth", "length", "to_trough"]
    table = pd.DataFrame(rows, columns=columns)
    if isinstance(index, pd.DatetimeIndex):
        # Keeps date columns as dates even when nothing has recovered (all NaT).
        for column in ["peak", "trough", "recovery"]:
            table[column] = pd.Series(pd.DatetimeIndex(table[column], tz=index.tz))
    table = table.sort_values("depth", kind="stable", ignore_index=True)
    return table if top is None else table.head(top)


def calmar_ratio(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annual growth per unit of worst loss: CAGR / |max drawdown| (Young, 1991).

    The original looks at the last 36 months; pass that slice for the original version. NaN
    when there was no drawdown, where the ratio is not defined.
    """
    worst = max_drawdown(_clean(equity))
    if worst == 0:
        return float("nan")
    return cagr(equity, periods_per_year) / abs(worst)


def ulcer_index(equity: pd.Series) -> float:
    """Root mean square drawdown (Martin & McCann, 1989).

    Formula::

        ulcer = sqrt(mean_t drawdown_t^2)

    Unlike the max drawdown it grows with the *time* spent under water, not only with the
    worst day. As a fraction (0.05 = 5%); the authors quote it in percent.
    """
    return float(np.sqrt(np.mean(drawdown_series(equity) ** 2)))


def _clean(equity: pd.Series) -> pd.Series:
    e = pd.Series(equity, dtype=float).dropna()
    if e.empty:
        raise ValueError("equity is empty")
    if (e <= 0).any() or np.isinf(e).any():
        raise ValueError("equity must be finite and strictly positive")
    return e
