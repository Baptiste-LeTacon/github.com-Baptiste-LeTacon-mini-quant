import numpy as np
import pandas as pd
import pytest

from mini_quant import data


@pytest.fixture
def fake_download(monkeypatch):
    """Replace the network call with fake prices and count the calls."""
    calls = []
    full_index = pd.bdate_range("2020-01-01", "2020-03-31")

    def _fake(ticker, start, end):
        calls.append(ticker)
        idx = full_index[(full_index >= start) & (full_index < (end or "2100-01-01"))]
        values = np.arange(1, len(idx) + 1, dtype=float)
        s = pd.Series(values, index=idx, name=ticker)
        if ticker == "LATE":  # starts trading later than the others
            s.iloc[:5] = np.nan
            s = s.dropna()
        if ticker == "GAP":  # one missing day in the middle
            s = s.drop(s.index[10])
        return s

    monkeypatch.setattr(data, "_download", _fake)
    return calls


def test_load_prices_shape(tmp_path, fake_download):
    prices = data.load_prices(["A", "B"], "2020-01-01", "2020-02-01", cache_dir=tmp_path)
    assert list(prices.columns) == ["A", "B"]
    assert prices.index.is_monotonic_increasing
    assert prices.index.max() < pd.Timestamp("2020-02-01")
    assert not prices.isna().any().any()


def test_cache_avoids_second_download(tmp_path, fake_download):
    data.load_prices(["A"], "2020-01-01", "2020-02-01", cache_dir=tmp_path)
    data.load_prices(["A"], "2020-01-01", "2020-02-01", cache_dir=tmp_path)
    assert fake_download == ["A"]
    assert (tmp_path / "A.csv").exists()


def test_leading_gaps_dropped_and_inner_gaps_forward_filled(tmp_path, fake_download):
    prices = data.load_prices(["A", "LATE", "GAP"], "2020-01-01", "2020-03-01", cache_dir=tmp_path)
    # Rows before LATE starts are dropped, never back-filled.
    assert prices.index[0] == pd.bdate_range("2020-01-01", periods=6)[-1]
    # The missing GAP day reuses the previous day's price (forward fill).
    gap_day = pd.bdate_range("2020-01-01", periods=11)[-1]
    prev_day = pd.bdate_range("2020-01-01", periods=10)[-1]
    assert prices.loc[gap_day, "GAP"] == prices.loc[prev_day, "GAP"]


def test_empty_tickers_rejected(tmp_path):
    with pytest.raises(ValueError):
        data.load_prices([], "2020-01-01", cache_dir=tmp_path)
