"""Event-driven backtest engine.

Roadmap step 2: loop over bars, ask the strategy for target positions,
fill orders with transaction costs and slippage, track equity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_bps: float = 1.0  # cost per trade, in basis points of notional
    slippage_bps: float = 1.0  # adverse price move per trade, in basis points


@dataclass
class BacktestResult:
    equity: pd.Series = field(default_factory=pd.Series)
    positions: pd.DataFrame = field(default_factory=pd.DataFrame)
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)


class Backtester:
    def __init__(self, prices: pd.DataFrame, strategy, config: BacktestConfig | None = None):
        self.prices = prices
        self.strategy = strategy
        self.config = config or BacktestConfig()

    def run(self) -> BacktestResult:
        """Run the backtest.

        TODO:
        - for each date t, call strategy.target_positions(prices up to t)
        - trade at t+1 (never use data from the future)
        - apply commission and slippage on every change in position
        - record equity, positions and trades
        """
        raise NotImplementedError
