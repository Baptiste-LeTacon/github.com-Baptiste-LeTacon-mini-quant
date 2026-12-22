"""Does a signal predict returns, and is a strategy more than known factors?

Two complementary tools:

* the *information coefficient* (IC), the rank correlation across assets between
  today's signal and the next returns. It judges the signal itself, before any choice
  of weights or costs. Values of 0.02 to 0.05 are already considered useful;
* the *factor regression*, which splits the returns of a strategy into exposures to
  known factors (beta) and what they do not explain (alpha).

Daily observations are not independent (overlapping horizons, slow signals), so all
t-statistics use the standard errors of Newey & West (1987), which stay valid under
autocorrelation and changing volatility. Ordinary ones would be too optimistic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from mini_quant.metrics import TRADING_DAYS


@dataclass
class ICResult:
    series: pd.Series  # IC of each date (dates without enough assets are dropped)
    mean: float
    std: float
    t_stat: float  # Newey-West
    hit_rate: float  # share of dates with IC > 0
    n_obs: int
    lags: int


@dataclass
class RegressionResult:
    alpha: float  # annualised: per-period intercept x periods_per_year
    alpha_t: float
    betas: pd.Series
    beta_t: pd.Series
    r2: float
    r2_adj: float
    n_obs: int
    lags: int
    residuals: pd.Series


def newey_west_lags(n_obs: int) -> int:
    """Usual rule of thumb: floor(4 * (T / 100)^(2/9)), after Newey & West (1994)."""
    return int(4 * (n_obs / 100) ** (2 / 9))


def _hac_fit(y: np.ndarray, x: np.ndarray, lags: int):
    return sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def mean_tstat(values: pd.Series, lags: int | None = None) -> float:
    """Newey-West t-statistic of "the mean is 0".

    Formula, with e_t = x_t - mean(x) and L lags::

        S = g_0 + 2 * sum_{l=1..L} (1 - l / (L+1)) * g_l,   g_l = sum_t e_t e_{t-l} / T
        t = mean(x) / sqrt(S / T)

    NaN with fewer than 3 values or without any variation.
    """
    x = pd.Series(values, dtype=float).dropna().to_numpy()
    if len(x) < 3 or x.std() < 1e-14:
        return float("nan")
    lags = newey_west_lags(len(x)) if lags is None else lags
    if lags < 0:
        raise ValueError("lags must be non-negative")
    fit = _hac_fit(x, np.ones((len(x), 1)), min(lags, len(x) - 1))
    return float(fit.tvalues[0])


def forward_returns(prices: pd.DataFrame, horizon: int = 1, delay: int = 1) -> pd.DataFrame:
    """Return earned over ``horizon`` days by a signal observed at the close of t.

    Formula::

        f_t = P_{t+delay+horizon} / P_{t+delay} - 1

    ``delay=1`` matches the backtester, which fills at the close of t+1. With 0, the
    signal would trade at the very price it was computed from, which flatters
    short-term reversal in particular. This frame looks into the future on purpose:
    use it to judge a signal, never to build one.
    """
    if horizon < 1 or delay < 0:
        raise ValueError("need horizon >= 1 and delay >= 0")
    return prices.shift(-delay - horizon) / prices.shift(-delay) - 1.0


def _aligned(signal: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    if not (signal.index.equals(prices.index) and signal.columns.equals(prices.columns)):
        raise ValueError("signal and prices must have the same index and columns")
    return signal.replace([np.inf, -np.inf], np.nan)


def information_coefficient(
    signal: pd.DataFrame,
    prices: pd.DataFrame,
    horizon: int = 1,
    delay: int = 1,
    min_assets: int = 5,
    lags: int | None = None,
) -> ICResult:
    """Spearman rank correlation between the signal and forward returns, per date.

    Ranks make it insensitive to outliers and to any increasing transformation of the
    signal. Dates with fewer than ``min_assets`` assets, or where all signals are equal,
    are dropped. The number of Newey-West lags is at least ``horizon - 1``, the number of
    neighbouring days whose forward returns overlap.
    """
    if min_assets < 3:
        raise ValueError("min_assets must be at least 3")
    x = _aligned(signal, prices)
    y = forward_returns(prices, horizon, delay)
    both = x.notna() & y.notna()
    enough = both.sum(axis=1) >= min_assets
    # Spearman = Pearson correlation of the ranks, among assets that have both values.
    rx = x.where(both)[enough].rank(axis=1)
    ry = y.where(both)[enough].rank(axis=1)
    rx = rx.sub(rx.mean(axis=1), axis=0)
    ry = ry.sub(ry.mean(axis=1), axis=0)
    norm = np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))
    ic = ((rx * ry).sum(axis=1) / norm.where(norm > 0)).dropna().rename("ic")

    n = len(ic)
    if lags is None:
        lags = max(newey_west_lags(n), horizon - 1)
    return ICResult(
        series=ic,
        mean=float(ic.mean()),
        std=float(ic.std(ddof=1)),
        t_stat=mean_tstat(ic, lags),
        hit_rate=float((ic > 0).mean()) if n else float("nan"),
        n_obs=n,
        lags=lags,
    )


def ic_decay(
    signal: pd.DataFrame,
    prices: pd.DataFrame,
    horizons: Sequence[int] = (1, 5, 10, 21, 63),
    delay: int = 1,
    min_assets: int = 5,
) -> pd.DataFrame:
    """Mean IC by horizon: how long does the information last?

    A signal whose IC fades within days needs frequent, costly trading; one that is
    still growing at three months can be traded slowly.

    Returns:
        DataFrame indexed by horizon with columns ``mean_ic``, ``t_stat``, ``n_obs``.
    """
    if not len(horizons):
        raise ValueError("horizons is empty")
    rows = {}
    for h in horizons:
        ic = information_coefficient(signal, prices, h, delay, min_assets)
        rows[h] = {"mean_ic": ic.mean, "t_stat": ic.t_stat, "n_obs": ic.n_obs}
    out = pd.DataFrame.from_dict(rows, orient="index").astype({"n_obs": int})
    return out.rename_axis("horizon")


def quantile_returns(
    signal: pd.DataFrame,
    prices: pd.DataFrame,
    n_quantiles: int = 5,
    horizon: int = 1,
    delay: int = 1,
) -> pd.DataFrame:
    """Equal-weighted forward return of each signal bucket, per date.

    Columns are ``Q1`` (lowest signal) to ``Qn`` (highest) and ``spread`` = Qn - Q1. The
    average of a good signal rises steadily from Q1 to Qn: if only one bucket stands out,
    the effect may come from a few assets. Dates with fewer assets than buckets, or with
    an empty bucket because of ties, have NaN there.
    """
    if n_quantiles < 2:
        raise ValueError("n_quantiles must be at least 2")
    x = _aligned(signal, prices)
    y = forward_returns(prices, horizon, delay)
    both = x.notna() & y.notna()
    count = both.sum(axis=1).to_numpy()[:, None]
    ranks = x.where(both).rank(axis=1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        bucket = np.ceil(ranks * n_quantiles / count - 1e-9)  # 1..n, NaN stays NaN
    bucket = np.where(count >= n_quantiles, bucket, np.nan)

    values = np.where(both, y, 0.0)
    out = {}
    for q in range(1, n_quantiles + 1):
        member = bucket == q
        size = member.sum(axis=1)
        total = (values * member).sum(axis=1)
        out[f"Q{q}"] = np.divide(total, size, out=np.full(len(x), np.nan), where=size > 0)
    frame = pd.DataFrame(out, index=signal.index)
    frame["spread"] = frame[f"Q{n_quantiles}"] - frame["Q1"]
    return frame


def factor_regression(
    returns: pd.Series,
    factors: pd.DataFrame | pd.Series,
    lags: int | None = None,
    periods_per_year: int = TRADING_DAYS,
) -> RegressionResult:
    """Regress strategy returns on factor returns.

    Formula::

        r_t = alpha + beta_1 * f_1,t + ... + beta_k * f_k,t + e_t

    A large Sharpe ratio with an alpha close to 0 means the strategy repackages the
    factors, which can be bought cheaply. Both sides should be excess returns, or
    returns of self-financed portfolios. Dates missing on either side are dropped.

    Args:
        returns: periodic returns of the strategy.
        factors: periodic returns of the factors, one per column.
        lags: Newey-West lags; None applies ``newey_west_lags``.
        periods_per_year: used to annualise alpha.
    """
    if isinstance(factors, pd.Series):
        factors = factors.to_frame(factors.name if factors.name is not None else "factor")
    y = pd.Series(returns, dtype=float)
    data = pd.concat([y.rename("_y"), factors.astype(float)], axis=1, join="inner").dropna()
    n, k = len(data), factors.shape[1]
    if n < k + 3:
        raise ValueError("not enough common observations for the regression")
    x = np.column_stack([np.ones(n), data.iloc[:, 1:].to_numpy()])
    # Rescaled columns, so that the check does not depend on the size of the returns.
    if np.linalg.matrix_rank(x / np.abs(x).max(axis=0).clip(min=1e-300)) < k + 1:
        raise ValueError("factors are constant or collinear")
    lags = newey_west_lags(n) if lags is None else lags
    if lags < 0:
        raise ValueError("lags must be non-negative")
    fit = _hac_fit(data.iloc[:, 0].to_numpy(), x, lags)
    names = list(factors.columns)
    return RegressionResult(
        alpha=float(fit.params[0] * periods_per_year),
        alpha_t=float(fit.tvalues[0]),
        betas=pd.Series(fit.params[1:], index=names, name="beta"),
        beta_t=pd.Series(fit.tvalues[1:], index=names, name="t_stat"),
        r2=float(fit.rsquared),
        r2_adj=float(fit.rsquared_adj),
        n_obs=n,
        lags=lags,
        residuals=pd.Series(fit.resid, index=data.index, name="residual"),
    )


def rolling_beta(returns: pd.Series, benchmark: pd.Series, window: int = 252) -> pd.Series:
    """Beta to a benchmark over a moving window: cov(r, b) / var(b).

    A full-sample beta of 0 can hide +1 in some years and -1 in others; this shows it.
    """
    if window < 2:
        raise ValueError("window must be at least 2")
    pair = pd.concat([returns, benchmark], axis=1, join="inner").dropna().astype(float)
    r, b = pair.iloc[:, 0], pair.iloc[:, 1]
    var = b.rolling(window).var()
    return (r.rolling(window).cov(b) / var.where(var > 1e-16)).rename("beta")
