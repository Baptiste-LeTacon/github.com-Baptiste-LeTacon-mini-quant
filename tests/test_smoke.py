import mini_quant
from mini_quant.strategies import Strategy


def test_package_imports():
    assert mini_quant.__version__ == "0.1.0"
    assert Strategy is not None


# TODO: add tests for each metric, e.g.
# def test_max_drawdown_simple():
#     equity = pd.Series([100, 120, 90, 130])
#     assert max_drawdown(equity) == pytest.approx(-0.25)
