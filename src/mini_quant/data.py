"""Price data loading.

Download daily adjusted close prices with yfinance and cache them as CSV files,
so that repeated runs are fast and work offline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_CACHE_DIR = Path("data")


def _download(ticker: str, start: str, end: str | None) -> pd.Series:
    """Download one ticker's adjusted close prices from Yahoo Finance."""
    # Imported here so the rest of the package (and the tests) work without network
    # access or even without yfinance installed.
    import yfinance as yf

    # auto_adjust=True rewrites past prices for splits and dividends. Without it, a
    # 2-for-1 split would look like a -50% crash and the backtest would be wrong.
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"no data returned for {ticker!r}")

    close = df["Close"]
    # Recent yfinance versions return a column MultiIndex (field, ticker).
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.rename(ticker).astype(float)


def _load_one(ticker: str, start: str, end: str | None, cache_dir: Path) -> pd.Series:
    """Return one ticker's prices, from the cache when it covers [start, end]."""
    path = cache_dir / f"{ticker}.csv"
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else None

    if path.exists():
        cached = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        # Use the cache only if it covers the requested range. A missing end date
        # means "up to today", which the cache cannot promise, so we re-download.
        covers_start = cached.index.min() <= start_ts + pd.Timedelta(days=7)
        covers_end = end_ts is not None and cached.index.max() >= end_ts - pd.Timedelta(days=7)
        if covers_start and covers_end:
            return cached.rename(ticker).astype(float)

    series = _download(ticker, start, end)
    cache_dir.mkdir(parents=True, exist_ok=True)
    series.to_frame().to_csv(path)
    return series


def load_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Return a DataFrame of adjusted close prices (index: date, columns: tickers).

    Missing values are handled without look-ahead bias:

    * a gap *inside* a series (a holiday on one exchange only) is forward-filled,
      i.e. we reuse the last known price, which we did know on that day;
    * we never back-fill, because that would copy a future price into the past;
    * leading rows where some ticker has no price yet are dropped, so every
      strategy sees the same, complete history.

    Args:
        tickers: Yahoo Finance symbols, e.g. ["SPY", "QQQ"].
        start: first date, "YYYY-MM-DD".
        end: last date (exclusive, like yfinance), or None for today.
        cache_dir: folder for the CSV cache (ignored by git).
    """
    if not tickers:
        raise ValueError("tickers must not be empty")
    cache_dir = Path(cache_dir)

    columns = [_load_one(t, start, end, cache_dir) for t in tickers]
    prices = pd.concat(columns, axis=1).sort_index()

    # Keep only the requested range (the cache may hold more).
    prices = prices.loc[pd.Timestamp(start) :]
    if end is not None:
        prices = prices.loc[: pd.Timestamp(end) - pd.Timedelta(days=1)]

    prices = prices.ffill().dropna(how="any")
    prices.index.name = "date"
    return prices[tickers]
