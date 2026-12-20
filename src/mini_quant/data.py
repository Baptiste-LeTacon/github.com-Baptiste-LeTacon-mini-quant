"""Price data loading.

Roadmap step 1: download daily prices with yfinance and cache them locally.
"""

from __future__ import annotations

import pandas as pd


def load_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Return a DataFrame of adjusted close prices (index: date, columns: tickers).

    TODO:
    - download with yfinance (auto_adjust=True)
    - cache to data/<ticker>.csv so repeated runs work offline
    - drop or forward-fill missing values (think about look-ahead bias!)
    """
    raise NotImplementedError
