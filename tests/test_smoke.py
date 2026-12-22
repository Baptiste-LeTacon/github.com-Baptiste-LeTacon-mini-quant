import mini_quant
from mini_quant.strategies import Strategy


def test_package_imports():
    assert mini_quant.__version__ == "0.3.0"
    assert Strategy is not None
