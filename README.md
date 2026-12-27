# mini-quant

**A quant research lab in Python that asks the question most backtests avoid: was it skill, or luck?**

[![CI](https://github.com/Baptiste-LeTacon/github.com-Baptiste-LeTacon-mini-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/Baptiste-LeTacon/github.com-Baptiste-LeTacon-mini-quant/actions/workflows/ci.yml)

It backtests 292 strategies on 18 years of real ETF prices, then puts them through the statistics
designed to catch false discoveries. Around that core: option pricing, portfolio construction,
risk models and market microstructure, written from the papers with numpy and scipy.

**[Open the interactive report](docs/index.html)**: download the file and open it in a browser.

[![Report: each point is one strategy, before and after 2018](docs/img/report.png)](docs/index.html)

## What the lab found

| Question | Answer on real data |
|---|---|
| How many of the 292 strategies look significant one by one (5% level)? | **97** |
| How many are left after correcting for the 292 attempts (Holm, Benjamini-Hochberg)? | **0** |
| How many beat simply holding the 30 ETFs, one by one? | **17**, about what luck alone gives (15). After correction: **0** |
| The best strategy of 2008-2017 had a Sharpe of 1.01. What did it do after? | **0.19**, against 0.52 for equal weights |
| Best strategy of the full period: is its Sharpe of 0.77 convincing? | Deflated Sharpe **76%**, below the usual 95% |
| Do risk parity, HRP or Markowitz beat equal weights? | Not significantly, but drawdowns fall from -31% to about -20% |
| Does machine learning do better? | It predicts a little (out-of-sample rank correlation 0.056, t = 3.7) but its best Sharpe is 0.50, against 0.55 for equal weights |
| How badly can a careless test mislead? | On **random prices**, shuffled cross-validation shows a rank correlation of **0.37**. Testing on unseen periods shows 0.01 |
| Can one model fit the whole SPY volatility surface? | Heston: 200 options, 8 expiries, **0.39 vol point** error |
| Does a 99% VaR hold on SPY? | Gaussian fails (74 breaches for 39 expected); GARCH-filtered has the right count but still clusters a little |

Failing these tests does not prove that a strategy is worthless. It means that this data cannot tell it
apart from luck. Sharpe ratios are measured above T-bills and after costs.

**What "0 out of 292" can and cannot say.** With 18 years of data and 292 attempts, a strategy needs a
measured Sharpe of about 0.84 to pass Holm. The best one has 0.77. Only a true Sharpe near 1.03 would be
found 80% of the time, so a good but ordinary strategy would most likely be missed. And of the 97 that look
significant one by one, 96 only buy: against cash, they are mostly paid for the rise of the market. That is
why the third row compares them with equal weights. Both checks were added after the first results.

## The zones

| Package | What is inside | Papers |
|---|---|---|
| `validation/` | Deflated Sharpe, probability of backtest overfitting, stationary bootstrap, SPA test, purged CV | Bailey & Lopez de Prado, Hansen, Politis & Romano |
| `factors/` | Momentum, residual momentum, low volatility, trend, reversal; the 292-strategy zoo; IC and factor regressions | Moskowitz, Ooi & Pedersen |
| `fast/` | Vectorised engine, tested for exact agreement with the event-driven one, 45 to 80 times faster | |
| `ml/` | Ridge and gradient boosting on ranked signals, walk-forward training that waits for labels to be known, leakage report | Lopez de Prado, Friedman |
| `options/` | Black-Scholes and Greeks, binomial trees, Monte Carlo with variance reduction, Longstaff-Schwartz, Heston calibration | Heston, Andersen, Longstaff & Schwartz |
| `portfolio/` | Ledoit-Wolf, Markowitz, risk parity, HRP, Black-Litterman | Ledoit & Wolf, Lopez de Prado |
| `risk/` | VaR and expected shortfall, GARCH(1,1), Kupiec and Christoffersen tests, drawdowns | Christoffersen, Barone-Adesi |
| `microstructure/` | Limit order book, zero-intelligence flow, Hawkes processes, market making, informed traders, optimal execution | Avellaneda & Stoikov, Glosten & Milgrom, Almgren & Chriss |

More than 400 tests check the code against closed forms, published tables, brute-force versions and simulations
with a known answer.

New to these ideas? Read the [learning guide](docs/GUIDE.md).

## Reproduce the study

```bash
pip install -e ".[dev]"
python studies/run_lab.py        # downloads prices, writes studies/results/lab.json
python studies/build_report.py   # writes docs/index.html
```

The option study uses the live SPY chain, so its numbers change from day to day. The others use fixed dates,
although Yahoo may revise its adjusted prices.

---

# The event-driven backtester

The starting point of the project, and still the reference the fast engine is tested against.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                             # run the tests
python examples/run_examples.py    # download prices, backtest, write docs/img/*.png
```

```python
from mini_quant.backtest import Backtester, BacktestConfig
from mini_quant.data import load_prices
from mini_quant.strategies import MACrossover

prices = load_prices(["SPY"], "2010-01-01", "2025-01-01")
result = Backtester(
    prices, MACrossover(fast=50, slow=200), BacktestConfig(commission_bps=1, slippage_bps=2)
).run()
print(result.summary())  # cagr, sharpe, max_drawdown, turnover, n_trades, costs
```

## How it works

```
prices (yfinance, cached in data/)
   │
   ▼
for each day t:                                  Backtester.run()
   1. fill yesterday's orders at today's close   ← slippage + commission
   2. mark the portfolio to market               → equity, weights
   3. strategy.target_positions(prices[:t])      → orders for t+1
   │
   ▼
metrics (Sharpe, max drawdown, CAGR, turnover) and charts
```

| Module | Role |
|---|---|
| `data.py` | Download adjusted closes with yfinance, cache as CSV, forward-fill gaps (never back-fill). |
| `backtest.py` | Daily event loop, positions in shares, costs in basis points, trade log. |
| `strategies/ma_crossover.py` | **Trend**: long when the fast moving average is above the slow one. |
| `strategies/mean_reversion.py` | **Mean reversion**: short when the z-score is above +2, long below -2, exit near 0. |
| `strategies/pairs.py` | **Pairs trading**: OLS hedge ratio, Engle-Granger cointegration test, trade the spread's z-score. |
| `walk_forward.py` | Tune parameters on 2 years, trade them on the next 6 months, roll forward. |
| `metrics.py` | Sharpe ratio, max drawdown, CAGR, turnover. |
| `plotting.py` | Equity and drawdown charts. |

## Results

Daily data 2010–2024, 1 bp commission and 2 bp slippage per trade. Generated by
`python examples/run_examples.py`.

![SPY strategies](docs/img/spy_strategies.png)

![Pairs trading](docs/img/pairs.png)

![Walk-forward](docs/img/walk_forward.png)

| Strategy | CAGR | Sharpe | Max drawdown | Turnover/day | Trades |
|---|---|---|---|---|---|
| Buy & hold SPY | 14.1% | 0.86 | -33.7% | 0.000 | 2 |
| MA crossover 50/200 | 9.5% | 0.71 | -33.7% | 0.004 | 20 |
| Z-score mean reversion | 3.7% | 0.36 | -33.3% | 0.077 | 1146 |
| Pairs EWA/EWC | 0.0% | 0.02 | -4.5% | 0.007 | 320 |
| MA crossover, walk-forward (out of sample) | 8.0% | 0.64 | -29.1% | – | – |

What the numbers say (an honest reading, not a sales pitch):

- **Nothing beats buy & hold on SPY over 2010–2024**, a long bull market. That is the usual result.
- The **MA crossover** gives up return: it is out of the market part of the time and often
  re-enters late after a drop, so it misses part of the rebound.
- **Mean reversion** trades almost every week, so costs eat most of its edge (turnover 7.7%/day).
- **Pairs EWA/EWC** is almost flat: the pair was cointegrated (p < 0.05) only in a few periods,
  so the strategy stays out most of the time. Its risk is tiny (max drawdown -4.5%).
- The **walk-forward** MA (8.0% CAGR) is below the fixed 50/200 one (9.5%): choosing 50/200
  in hindsight is itself a bit of overfitting, which walk-forward testing removes.

These are backtests, not predictions: a strategy that worked on 2010–2024 can fail later.

## Principles

- **No look-ahead bias**: a decision at day *t* only uses data up to *t*; it trades at *t+1*.
  A test (`test_strategy_never_sees_the_future`) checks it.
- **Costs matter**: every backtest includes commission and slippage.
- **Out-of-sample first**: walk-forward testing tunes on one window and evaluates on the next.

## Roadmap

- [x] Data download and cache
- [x] Event-driven engine with costs and slippage
- [x] Moving-average crossover, z-score mean reversion, pairs trading
- [x] Metrics: Sharpe, max drawdown, CAGR, turnover
- [x] Walk-forward testing
- [x] Charts, tests and CI
- [x] Portfolio optimization (Markowitz, risk parity, HRP, Black-Litterman)
- [x] Factor model
- [x] Option pricing (Black-Scholes, Monte Carlo, Heston)
- [x] Overfitting tests, risk models, market microstructure
- [x] Machine learning signals, judged with purged cross-validation
- [x] Informed traders in the market-making simulation
- [ ] A universe that includes delisted assets, to remove survivorship bias
- [ ] Several competing market makers

## License

MIT
