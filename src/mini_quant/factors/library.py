"""The strategy zoo: a systematic family of a few hundred strategy variants.

Trying many variants and showing the best one is the most common way to fool
oneself in quantitative finance. To *measure* that effect one needs the full list of
trials, not only the winner. This module writes the list down explicitly: every
combination of signal, lookback, weighting scheme, long-only or long-short, with or
without volatility target. Nothing is removed for having performed badly.

All variants trade the whole universe. Families:

* ``momentum``, ``residual_momentum``, ``high_52w``, ``reversal``, ``low_vol``, ``skewness``:
  cross-sectional, three weighting schemes, rebalanced monthly;
* ``trend``: time-series momentum, ``signed`` scheme, rebalanced monthly;
* ``ma_crossover``, ``zscore``: the package's event-driven strategies, decided daily.

One frame of 4900 days x 30 assets takes about 1.2 MB, so the full grid is a few hundred
MB. ``iter_strategy_grid`` yields one variant at a time for that reason::

    returns = run_many(prices, iter_strategy_grid(prices))
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import pandas as pd

from mini_quant.factors import cross_section as cs
from mini_quant.fast.signals import ma_crossover_weights, zscore_weights

# After this many rows every signal of the default grid is available and has been
# through a month end. Compare strategies from there on: before, the slow ones hold
# nothing, and their flat start would distort Sharpe ratios.
WARMUP_DAYS = 280

SignalFn = Callable[..., pd.DataFrame]

# family -> (signal function, parameter sets)
CROSS_SECTIONAL: dict[str, tuple[SignalFn, list[dict[str, int]]]] = {
    "momentum": (
        cs.momentum,
        [{"lookback": n, "skip": 21} for n in (63, 126, 189, 252)],
    ),
    "residual_momentum": (
        cs.residual_momentum,
        [{"lookback": n, "skip": 21} for n in (126, 252)],
    ),
    "high_52w": (cs.high_52w, [{"lookback": n} for n in (126, 252)]),
    "reversal": (cs.short_term_reversal, [{"lookback": n} for n in (5, 10, 21)]),
    "low_vol": (cs.low_volatility, [{"lookback": n} for n in (21, 63, 126, 252)]),
    "skewness": (cs.skewness, [{"lookback": n} for n in (63, 126, 252)]),
}
TREND_LOOKBACKS = (63, 126, 189, 252)
MA_WINDOWS = ((5, 20), (10, 50), (10, 100), (20, 100), (20, 200), (50, 200))
# A z-score over n days cannot exceed (n - 1) / sqrt(n), i.e. 2.8 for n = 10: windows that
# short would almost never reach the highest entry threshold.
ZSCORE_LOOKBACKS = (20, 40, 60)
ZSCORE_ENTRIES = (1.5, 2.0, 2.5)
ZSCORE_EXIT = 0.5


@dataclass(frozen=True)
class StrategySpec:
    """Everything needed to rebuild one variant."""

    family: str
    params: dict[str, float] = field(hash=False)
    scheme: str
    long_short: bool
    vol_target: bool
    monthly: bool

    @property
    def signal_key(self) -> str:
        """Identifies the signal, shared by the variants that only package it differently."""
        return "_".join([self.family, *(f"{v:g}" for v in self.params.values())])

    @property
    def name(self) -> str:
        """Unique, readable name such as ``momentum_252_21|rank|ls|vt``."""
        parts = [self.signal_key, self.scheme, "ls" if self.long_short else "lo"]
        return "|".join(parts + ["vt" if self.vol_target else "raw"])


def strategy_specs() -> list[StrategySpec]:
    """The full list of variants, grouped so that equal signals follow each other."""
    signals: list[tuple[str, dict[str, float], Sequence[str], bool]] = []
    for family, (_, param_sets) in CROSS_SECTIONAL.items():
        signals += [(family, p, ("rank", "quantile", "zscore"), True) for p in param_sets]
    signals += [("trend", {"lookback": n}, ("signed",), True) for n in TREND_LOOKBACKS]
    signals += [("ma_crossover", {"fast": f, "slow": s}, ("equal",), False) for f, s in MA_WINDOWS]
    signals += [
        ("zscore", {"lookback": n, "entry_z": e, "exit_z": ZSCORE_EXIT}, ("equal",), False)
        for n in ZSCORE_LOOKBACKS
        for e in ZSCORE_ENTRIES
    ]
    return [
        StrategySpec(family, params, scheme, long_short, vol_target, monthly)
        for family, params, schemes, monthly in signals
        for scheme in schemes
        for long_short in (True, False)
        for vol_target in (False, True)
    ]


def grid_metadata(specs: Sequence[StrategySpec] | None = None) -> pd.DataFrame:
    """One row per variant, indexed by name. Needs no prices."""
    specs = strategy_specs() if specs is None else specs
    rows = [
        {
            "family": s.family,
            "signal": s.signal_key,
            "params": s.params,
            "scheme": s.scheme,
            "long_short": s.long_short,
            "vol_target": s.vol_target,
            "rebalance": "monthly" if s.monthly else "daily",
        }
        for s in specs
    ]
    return pd.DataFrame(rows, index=pd.Index([s.name for s in specs], name="name"))


def _signal(spec: StrategySpec, prices: pd.DataFrame) -> pd.DataFrame:
    """Raw signal, or long-short weights for the two event-driven strategies."""
    if spec.family == "trend":
        return cs.trend(prices, **spec.params)
    if spec.family == "ma_crossover":
        return ma_crossover_weights(prices, **spec.params, allow_short=True)
    if spec.family == "zscore":
        return zscore_weights(prices, **spec.params)
    return CROSS_SECTIONAL[spec.family][0](prices, **spec.params)


def iter_strategy_grid(
    prices: pd.DataFrame,
    specs: Sequence[StrategySpec] | None = None,
    target_vol: float = 0.10,
    max_leverage: float = 2.0,
) -> Iterator[tuple[str, StrategySpec, pd.DataFrame]]:
    """Yield (name, spec, target weights) for each variant.

    Without volatility target the gross exposure is at most 100%. With it, exposure is
    scaled to an expected annual volatility of ``target_vol``, up to ``max_leverage``.

    Args:
        prices: clean price frame (dates x tickers) with a DatetimeIndex.
        specs: variants to build; None = ``strategy_specs()``.
        target_vol: annual volatility of the ``vt`` variants.
        max_leverage: cap on their gross exposure.
    """
    specs = strategy_specs() if specs is None else specs
    # The covariances are the same for every variant: compute them once.
    needs_cov = any(s.vol_target for s in specs)
    covariance = cs.rolling_covariance(prices) if needs_cov else None

    key: str | None = None
    signal = pd.DataFrame()
    for spec in specs:
        if spec.signal_key != key:
            key, signal = spec.signal_key, _signal(spec, prices)
        if spec.scheme == "equal":
            # The long-only version of these strategies simply skips the short trades.
            weights = signal if spec.long_short else signal.clip(lower=0.0)
        else:
            weights = cs.to_weights(signal, spec.scheme, spec.long_short)
        if spec.vol_target:
            weights = cs.volatility_target(
                weights, prices, target_vol, max_leverage, covariance=covariance
            )
        if spec.monthly:
            weights = cs.rebalance_monthly(weights)
        yield spec.name, spec, weights


def build_strategy_grid(
    prices: pd.DataFrame, specs: Sequence[StrategySpec] | None = None
) -> dict[str, pd.DataFrame]:
    """The whole grid in memory, as ``{name: target weights}``.

    About 1.2 MB per variant for 4900 days x 30 assets; prefer ``iter_strategy_grid`` when
    each variant is needed only once. ``grid_metadata()`` describes the variants.
    """
    return {name: weights for name, _, weights in iter_strategy_grid(prices, specs)}
