"""Download real prices, run every strategy and write the README charts.

Usage:
    python examples/run_examples.py

It writes PNG files to docs/img/ and prints a Markdown table of metrics.
The first run needs internet access (Yahoo Finance); later runs use data/ as cache.
"""

from __future__ import annotations

import pandas as pd

from mini_quant import metrics
from mini_quant.backtest import BacktestConfig, Backtester
from mini_quant.data import load_prices
from mini_quant.plotting import plot_equity
from mini_quant.strategies import MACrossover, PairsTrading, Strategy, ZScoreMeanReversion
from mini_quant.walk_forward import walk_forward

START, END = "2010-01-01", "2025-01-01"
IMG = "docs/img"
CONFIG = BacktestConfig(initial_cash=100_000, commission_bps=1.0, slippage_bps=2.0)


class BuyAndHold(Strategy):
    """Benchmark: put everything in the assets on day one and never trade again."""

    def target_positions(self, history: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0 / history.shape[1], index=history.columns)


def fmt(summary: dict) -> str:
    return (
        f"{summary['cagr']:.1%} | {summary['sharpe']:.2f} | {summary['max_drawdown']:.1%} | "
        f"{summary['turnover']:.3f} | {summary['n_trades']:.0f}"
    )


def main() -> None:
    rows = []

    # 1) Trend following and mean reversion on the S&P 500 ETF.
    spy = load_prices(["SPY"], START, END)
    start = spy.index[200]  # same start for everyone, after the longest warm-up
    runs = {
        "Buy & hold SPY": BuyAndHold(),
        "MA crossover 50/200": MACrossover(fast=50, slow=200),
        "Z-score mean reversion": ZScoreMeanReversion(lookback=20, entry_z=2.0, exit_z=0.5),
    }
    results = {name: Backtester(spy, s, CONFIG).run(start=start) for name, s in runs.items()}
    for name, res in results.items():
        rows.append(f"| {name} | {fmt(res.summary())} |")
    plot_equity(
        {name: r.equity for name, r in results.items()},
        f"{IMG}/spy_strategies.png",
        "SPY: trend following vs mean reversion (after costs)",
        benchmark="Buy & hold SPY",
    )

    # 2) Pairs trading on two commodity-driven country ETFs: Australia vs Canada.
    pair = load_prices(["EWA", "EWC"], START, END)
    pairs = Backtester(pair, PairsTrading("EWA", "EWC", lookback=60, entry_z=2.0), CONFIG).run(
        start=pair.index[252]
    )
    rows.append(f"| Pairs EWA/EWC | {fmt(pairs.summary())} |")
    plot_equity(
        {"Pairs EWA / EWC": pairs.equity},
        f"{IMG}/pairs.png",
        "Pairs trading EWA vs EWC: market-neutral spread trades",
    )

    # 3) Walk-forward: re-tune the MA windows every 6 months on the previous 2 years.
    grid = {"fast": [10, 20, 50], "slow": [100, 150, 200]}
    wf = walk_forward(
        spy, MACrossover, grid, train_size=504, test_size=126, config=CONFIG, warmup=200
    )
    wf_summary = {
        "cagr": metrics.cagr(wf.equity),
        "sharpe": metrics.sharpe_ratio(wf.returns),
        "max_drawdown": metrics.max_drawdown(wf.equity),
        "turnover": float("nan"),
        "n_trades": float("nan"),
    }
    rows.append(f"| MA crossover, walk-forward (out of sample) | {fmt(wf_summary)} |")
    bench = spy["SPY"].loc[wf.equity.index[0] :]
    plot_equity(
        {"Buy & hold SPY": bench, "MA crossover, walk-forward": wf.equity},
        f"{IMG}/walk_forward.png",
        "Out-of-sample MA crossover, parameters re-tuned every 6 months",
        benchmark="Buy & hold SPY",
    )
    print("| Strategy | CAGR | Sharpe | Max drawdown | Turnover/day | Trades |")
    print("|---|---|---|---|---|---|")
    print("\n".join(rows))
    print()
    folds = wf.folds[["test_start", "test_end", "params", "train_score", "test_score"]]
    print(folds.to_string(index=False, float_format="%.2f"))


if __name__ == "__main__":
    main()
