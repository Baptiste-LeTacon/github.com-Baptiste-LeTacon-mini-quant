import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def dates():
    return pd.bdate_range("2020-01-01", periods=300)


@pytest.fixture
def random_prices(dates):
    """Two random-walk price series, reproducible thanks to the fixed seed."""
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0003, 0.01, size=(len(dates), 2))
    return pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=["A", "B"])
