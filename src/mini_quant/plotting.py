"""Charts for backtest results: equity curves on top, drawdowns underneath."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed (works in CI)
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# Fixed categorical order: the same series keeps the same color in every chart.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BENCHMARK_COLOR = "#9c9c9c"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)


def plot_equity(
    curves: Mapping[str, pd.Series],
    path: str | Path,
    title: str,
    benchmark: str | None = None,
) -> Path:
    """Save a two-panel chart: growth of 1 (log scale) and drawdown from the peak.

    Args:
        curves: name -> equity curve. Each is rescaled to start at 1.
        path: output PNG file.
        title: chart title.
        benchmark: name of the curve drawn in gray as the reference (e.g. buy & hold).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(9, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]}
    )
    colors = iter(SERIES_COLORS)
    for name, equity in curves.items():
        growth = equity / equity.iloc[0]
        drawdown = growth / growth.cummax() - 1.0
        color = BENCHMARK_COLOR if name == benchmark else next(colors)
        ax_eq.plot(growth.index, growth, color=color, linewidth=1.6, label=name)
        ax_dd.plot(drawdown.index, drawdown * 100, color=color, linewidth=1.2)
        # Direct label at the end of each line, in text color.
        ax_eq.annotate(
            f"{growth.iloc[-1]:.2f}x",
            (growth.index[-1], growth.iloc[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=TEXT,
        )

    lo = min((c / c.iloc[0]).min() for c in curves.values())
    hi = max((c / c.iloc[0]).max() for c in curves.values())
    if hi / lo > 1.5:
        # Log scale for big moves: the same % change has the same height everywhere.
        ax_eq.set_yscale("log")
        # Readable ticks: "0.8x, 1x, 1.5x, 2x" instead of "2 x 10^0".
        ax_eq.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
        ax_eq.yaxis.set_minor_formatter(NullFormatter())
        ax_eq.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
        ylabel = "Growth of 1 (log scale)"
    else:
        # Small moves: a linear axis is easier to read.
        ax_eq.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}x"))
        ylabel = "Growth of 1"
    ax_eq.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    ax_eq.legend(frameon=False, fontsize=9, loc="upper left")
    ax_eq.set_title(title, loc="left", color=TEXT, fontsize=12)
    ax_dd.set_ylabel("Drawdown (%)", color=TEXT_SECONDARY, fontsize=9)
    for ax in (ax_eq, ax_dd):
        _style(ax)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
