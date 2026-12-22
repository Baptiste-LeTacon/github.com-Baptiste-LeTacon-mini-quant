import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mini_quant.metrics import max_drawdown
from mini_quant.risk import calmar_ratio, drawdown_series, drawdown_table, ulcer_index


@pytest.mark.parametrize("tz", [None, "Europe/Paris"])
def test_table_by_hand(tz):
    dates = pd.bdate_range("2024-01-01", periods=9, tz=tz)
    equity = pd.Series([100, 120, 120, 90, 108, 120, 150, 135, 140.0], index=dates)
    table = drawdown_table(equity)
    assert len(table) == 2
    deep, open_ = table.iloc[0], table.iloc[1]
    # The peak is the *last* day at 120, and touching 120 again is a recovery.
    assert (deep["peak"], deep["trough"], deep["recovery"]) == (dates[2], dates[3], dates[5])
    assert deep["depth"] == pytest.approx(-0.25)
    assert (deep["length"], deep["to_trough"]) == (3, 1)
    # Still under water at the end.
    assert (open_["peak"], open_["trough"]) == (dates[6], dates[7])
    assert pd.isna(open_["recovery"])
    assert open_["depth"] == pytest.approx(-0.10) and open_["length"] == 2
    assert len(drawdown_table(equity, top=1)) == 1


def test_no_drawdown():
    equity = pd.Series([1.0, 1.0, 2.0, 3.0], index=pd.bdate_range("2024-01-01", periods=4))
    assert drawdown_table(equity).empty
    assert ulcer_index(equity) == 0.0
    assert np.isnan(calmar_ratio(equity))


@settings(max_examples=100, deadline=None)
@given(st.lists(st.integers(1, 20), min_size=1, max_size=60))
def test_table_is_consistent_with_the_equity_curve(values):
    e = pd.Series(values, dtype=float)
    table = drawdown_table(e)
    worst = table["depth"].min() if len(table) else 0.0
    assert worst == pytest.approx(max_drawdown(e))
    assert table["depth"].is_monotonic_increasing
    under_water = 0
    for row in table.itertuples():
        assert e[row.trough] / e[row.peak] - 1 == pytest.approx(row.depth)
        recovered = not pd.isna(row.recovery)
        end = int(row.recovery) if recovered else len(e)
        inside = e.iloc[row.peak + 1 : end]
        assert (inside < e[row.peak]).all() and inside.min() == e[row.trough]
        if recovered:
            assert e[end] >= e[row.peak] and row.length == end - row.peak
        under_water += len(inside)
    # Every day under water belongs to exactly one drawdown.
    assert under_water == (drawdown_series(e) < 0).sum()


def test_calmar_and_ulcer_by_hand():
    # Two years (periods_per_year=2): 100 -> 121 is 10% a year; the worst drop is 20%.
    equity = pd.Series([100, 125, 100, 110, 121.0])
    assert calmar_ratio(equity, periods_per_year=2) == pytest.approx(0.10 / 0.20)
    expected = np.sqrt((0.2**2 + 0.12**2 + 0.032**2) / 5)
    assert ulcer_index(equity) == pytest.approx(expected)


def test_ulcer_grows_with_time_under_water():
    short = pd.Series([100, 80, 100, 100, 100.0])
    long = pd.Series([100, 80, 80, 80, 100.0])
    assert max_drawdown(short) == max_drawdown(long)
    assert ulcer_index(long) == pytest.approx(np.sqrt(3) * ulcer_index(short))


def test_bad_inputs():
    with pytest.raises(ValueError, match="empty"):
        drawdown_table(pd.Series(dtype=float))
    with pytest.raises(ValueError, match="positive"):
        ulcer_index(pd.Series([1.0, -1.0]))
    with pytest.raises(ValueError, match="top"):
        drawdown_table(pd.Series([1.0, 2.0]), top=0)
