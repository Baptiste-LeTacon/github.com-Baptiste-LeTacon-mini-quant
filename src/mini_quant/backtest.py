"""Event-driven backtest engine.

The engine walks through the price history one day at a time, like a trader would:

1. at the close of day t, the strategy sees prices up to t (never later) and
   returns target weights (fraction of equity per asset, negative = short);
2. those orders are filled at the close of day t+1, so a signal can never trade
   on the very price that produced it (no look-ahead bias);
3. every fill pays slippage (we buy a bit higher and sell a bit lower than the
   close) and a commission, both in basis points of the traded notional;
4. the portfolio (cash + shares) is marked to market at each close.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mini_quant import metrics

BPS = 1e-4  # one basis point = 0.01%


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_bps: float = 1.0  # cost per trade, in basis points of notional
    slippage_bps: float = 1.0  # adverse price move per trade, in basis points


@dataclass
class BacktestResult:
    equity: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    positions: pd.DataFrame = field(default_factory=pd.DataFrame)
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def returns(self) -> pd.Series:
        """Daily simple returns of the equity curve."""
        return self.equity.pct_change().dropna()

    def summary(self, risk_free: float = 0.0) -> dict[str, float]:
        """Headline metrics of the backtest."""
        costs = 0.0
        if not self.trades.empty:
            costs = float((self.trades["commission"] + self.trades["slippage"]).sum())
        return {
            "total_return": float(self.equity.iloc[-1] / self.equity.iloc[0] - 1.0),
            "cagr": metrics.cagr(self.equity),
            "sharpe": metrics.sharpe_ratio(self.returns, risk_free=risk_free),
            "max_drawdown": metrics.max_drawdown(self.equity),
            "turnover": metrics.turnover(self.positions),
            "n_trades": float(len(self.trades)),
            "costs": costs,
        }


class Backtester:
    def __init__(self, prices: pd.DataFrame, strategy, config: BacktestConfig | None = None):
        if prices.empty:
            raise ValueError("prices must not be empty")
        if prices.isna().any().any():
            raise ValueError("prices contain NaN; clean them first (see data.load_prices)")
        if (prices <= 0).any().any():
            raise ValueError("prices must be strictly positive")
        self.prices = prices.sort_index()
        self.strategy = strategy
        self.config = config or BacktestConfig()

    def run(self, start=None) -> BacktestResult:
        """Run the backtest.

        Args:
            start: first date on which the strategy may decide. Rows before it are
                only warm-up history (e.g. for a 100-day moving average). The equity
                curve starts on that date with ``initial_cash``. None = first row.
        """
        prices = self.prices
        tickers = list(prices.columns)
        px = prices.to_numpy(dtype=float)  # numpy is much faster inside the loop
        dates = prices.index
        n_days = len(dates)

        start_idx = 0 if start is None else int(dates.searchsorted(pd.Timestamp(start)))
        if start_idx >= n_days:
            raise ValueError("start is after the last date")

        # Stateful strategies (e.g. "stay in the trade until z goes back to 0")
        # must forget what happened in a previous run.
        if hasattr(self.strategy, "reset"):
            self.strategy.reset()

        cfg = self.config
        cash = cfg.initial_cash
        shares = np.zeros(len(tickers))
        pending: np.ndarray | None = None  # weights decided yesterday, filled today

        equity_curve = np.empty(n_days - start_idx)
        weights_curve = np.empty((n_days - start_idx, len(tickers)))
        trades: list[dict] = []

        for i in range(start_idx, n_days):
            price = px[i]

            # 1) Fill yesterday's orders at today's close.
            if pending is not None:
                equity_before = cash + shares @ price
                target_shares = pending * equity_before / price
                delta = target_shares - shares
                # Skip dust trades (rounding noise) to avoid paying fees for nothing.
                delta[np.abs(delta * price) < 1e-8 * max(equity_before, 1.0)] = 0.0

                for j in np.flatnonzero(delta):
                    side = np.sign(delta[j])
                    # Slippage: we pay more when buying and receive less when selling.
                    fill = price[j] * (1.0 + side * cfg.slippage_bps * BPS)
                    notional = abs(delta[j]) * fill
                    commission = notional * cfg.commission_bps * BPS
                    cash -= delta[j] * fill + commission
                    shares[j] += delta[j]
                    trades.append(
                        {
                            "date": dates[i],
                            "ticker": tickers[j],
                            "shares": float(delta[j]),
                            "price": float(fill),
                            "notional": float(notional),
                            "commission": float(commission),
                            "slippage": float(abs(delta[j]) * abs(fill - price[j])),
                        }
                    )
                pending = None

            # 2) Mark to market at the close.
            equity = cash + shares @ price
            k = i - start_idx
            equity_curve[k] = equity
            weights_curve[k] = shares * price / equity if equity > 0 else 0.0
            if equity <= 0:
                # Bankrupt: stop here, the rest of the curve would be meaningless.
                equity_curve = equity_curve[: k + 1]
                weights_curve = weights_curve[: k + 1]
                break

            # 3) Decide on tomorrow's positions, using only data up to today.
            if i < n_days - 1:
                target = self.strategy.target_positions(prices.iloc[: i + 1])
                target = pd.Series(target, dtype=float).reindex(tickers).fillna(0.0)
                pending = target.to_numpy()

        index = dates[start_idx : start_idx + len(equity_curve)]
        trades_df = pd.DataFrame(
            trades,
            columns=["date", "ticker", "shares", "price", "notional", "commission", "slippage"],
        )
        return BacktestResult(
            equity=pd.Series(equity_curve, index=index, name="equity"),
            positions=pd.DataFrame(weights_curve, index=index, columns=tickers),
            trades=trades_df,
        )
