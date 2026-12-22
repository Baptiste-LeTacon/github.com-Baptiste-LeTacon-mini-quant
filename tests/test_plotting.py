import numpy as np
import pandas as pd

from mini_quant.plotting import plot_equity


def test_plot_equity_writes_png(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=50)
    a = pd.Series(100 * np.exp(np.linspace(0, 0.1, 50)), index=idx)
    b = pd.Series(100 * np.exp(np.linspace(0, -0.05, 50)), index=idx)
    out = plot_equity({"A": a, "B": b}, tmp_path / "x.png", "test", benchmark="B")
    assert out.exists() and out.stat().st_size > 0
