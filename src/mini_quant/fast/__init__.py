"""Vectorised backtesting: the same accounting as ``Backtester``, much faster."""

from mini_quant.fast.engine import FastResult, run_many, run_weights
from mini_quant.fast.signals import ma_crossover_weights, zscore_weights

__all__ = ["FastResult", "ma_crossover_weights", "run_many", "run_weights", "zscore_weights"]
