# mini-quant

A small, readable **event-driven backtester** in Python with three classic strategies,
built as a learning project.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Layout

```
src/mini_quant/
  data.py            # download & cache prices (yfinance)
  backtest.py        # engine: positions, costs, slippage, equity
  metrics.py         # Sharpe, max drawdown, CAGR, turnover
  strategies/
    base.py          # Strategy interface
    ma_crossover.py  # trend following
    mean_reversion.py# z-score mean reversion
    pairs.py         # cointegration pairs trading
tests/               # pytest
notebooks/           # exploration & charts
```

## Roadmap

- [ ] **1. Data**: download daily prices with yfinance, cache locally
- [ ] **2. Engine**: event loop, positions, transaction costs, slippage
- [ ] **3. Strategies**
  - [ ] Moving-average crossover (trend)
  - [ ] Z-score mean reversion
  - [ ] Pairs trading (cointegration)
- [ ] **4. Metrics**: Sharpe, max drawdown, CAGR, turnover
- [ ] **5. Walk-forward testing** to limit overfitting
- [ ] **6. Report**: equity curve and drawdown charts in this README
- [ ] Tests for every metric and the engine; CI green

### Later
- Portfolio optimization (Markowitz, risk parity)
- Factor model
- Option pricing (Black-Scholes, Monte Carlo)

## Principles

- **No look-ahead bias**: a decision at day *t* only uses data up to *t*; it trades at *t+1*.
- **Costs matter**: every backtest includes commission and slippage.
- **Out-of-sample first**: tune on one window, evaluate on the next.

## License

MIT
