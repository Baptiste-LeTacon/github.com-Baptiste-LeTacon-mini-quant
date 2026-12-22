"""Cross-sectional signals and how to turn them into portfolios.

A *signal* is a frame (dates x assets) where a higher value means a higher
expected return. Row t uses prices up to t only, and is NaN during warm-up.
Building a strategy then takes up to three independent steps::

    signal  -> to_weights          who to hold, long and short
            -> volatility_target   how much risk to take
            -> rebalance_monthly   how often to trade

Keeping them apart lets us change one while holding the others fixed, which is
how one learns whether a result comes from the signal or from the packaging.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from mini_quant.metrics import TRADING_DAYS

Scheme = Literal["rank", "quantile", "zscore", "signed"]


def _returns(prices: pd.DataFrame) -> pd.DataFrame:
    # fill_method=None: a missing price must give a missing return, not a fake 0%.
    return prices.pct_change(fill_method=None)


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


# --- Signals ---------------------------------------------------------------------


def momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Past return, leaving out the most recent month ("12-1 momentum").

    Formula::

        signal_t = P_{t-skip} / P_{t-lookback} - 1

    The last month is skipped because returns tend to reverse at that horizon.
    Reference: Jegadeesh & Titman (1993).
    """
    _need(0 <= skip < lookback, "need 0 <= skip < lookback")
    return prices.shift(skip) / prices.shift(lookback) - 1.0


def short_term_reversal(prices: pd.DataFrame, lookback: int = 21) -> pd.DataFrame:
    """Minus the return of the last month: recent losers tend to bounce.

    Reference: Jegadeesh (1990).
    """
    _need(lookback >= 1, "lookback must be at least 1")
    return -(prices / prices.shift(lookback) - 1.0)


def low_volatility(prices: pd.DataFrame, lookback: int = 63) -> pd.DataFrame:
    """Minus the annualised volatility: calm assets have earned more per unit of risk.

    Note that a dollar-neutral portfolio on this signal is *not* market-neutral: it
    is long low-beta and short high-beta assets. Reference: Ang, Hodrick, Xing &
    Zhang (2006).
    """
    _need(lookback >= 2, "lookback must be at least 2")
    return -_returns(prices).rolling(lookback).std() * np.sqrt(TRADING_DAYS)


def trend(prices: pd.DataFrame, lookback: int = 252, vol_com: int = 60) -> pd.DataFrame:
    """Time-series momentum: each asset against its own past, sized by 1 / volatility.

    Formula::

        signal_t = sign(P_t / P_{t-lookback} - 1) / sigma_t

    where sigma_t is an exponentially weighted volatility with a centre of mass of
    ``vol_com`` days. Unlike ``momentum``, all assets can be long (or short) at once,
    so use it with ``to_weights(..., scheme="signed")``.
    Reference: Moskowitz, Ooi & Pedersen (2012).
    """
    _need(lookback >= 1 and vol_com > 0, "lookback and vol_com must be positive")
    past = prices / prices.shift(lookback) - 1.0
    vol = _returns(prices).ewm(com=vol_com, min_periods=min(lookback, 20)).std()
    vol = vol.where(vol > 1e-8) * np.sqrt(TRADING_DAYS)  # a frozen price has no trend to size
    return np.sign(past) / vol


def high_52w(prices: pd.DataFrame, lookback: int = 252) -> pd.DataFrame:
    """Price divided by its highest close of the last year, in (0, 1].

    Reference: George & Hwang (2004).
    """
    _need(lookback >= 2, "lookback must be at least 2")
    return prices / prices.rolling(lookback).max()


def skewness(prices: pd.DataFrame, lookback: int = 126) -> pd.DataFrame:
    """Minus the skewness of daily returns: lottery-like assets tend to be overpriced.

    Reference: Amaya, Christoffersen, Jacobs & Vasquez (2015), who use intraday data;
    daily returns are a coarser version of the same idea.
    """
    _need(lookback >= 3, "lookback must be at least 3")
    return -_returns(prices).rolling(lookback).skew()


def residual_momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """Momentum of the part of returns that the market does not explain.

    Over the window [t-lookback+1, t-skip], with m the equal-weighted return of all
    assets::

        beta     = cov(r, m) / var(m)
        alpha    = mean(r) - beta * mean(m)
        signal_t = alpha / std(r - beta * m)

    Plain momentum loads on high-beta assets after a rally, and suffers when the
    market turns; removing beta reduces that. This is a one-factor, daily
    simplification of Blitz, Huij & Martens (2011), who use the three Fama-French
    factors on monthly data.
    """
    window = lookback - skip
    _need(skip >= 0 and window >= 20, "need skip >= 0 and lookback - skip >= 20")
    r = _returns(prices)
    m = r.mean(axis=1)
    mean_r, mean_m = r.rolling(window).mean(), m.rolling(window).mean()
    var_m = m.rolling(window).var()
    cov = (r.mul(m, axis=0).rolling(window).mean() - mean_r.mul(mean_m, axis=0)) * (
        window / (window - 1)
    )
    beta = cov.div(var_m, axis=0)
    resid_var = r.rolling(window).var() - beta * cov
    alpha = mean_r - beta.mul(mean_m, axis=0)
    return (alpha / np.sqrt(resid_var.where(resid_var > 1e-14))).shift(skip)


# --- Portfolio construction ------------------------------------------------------


def _scale(w: np.ndarray, gross: float) -> np.ndarray:
    """Scale each row to sum(|w|) = gross; rows without any position stay at zero."""
    total = np.abs(w).sum(axis=1, keepdims=True)
    return np.divide(gross * w, total, out=np.zeros_like(w), where=total > 1e-12)


def to_weights(
    signal: pd.DataFrame,
    scheme: Scheme = "rank",
    long_short: bool = True,
    gross: float = 1.0,
    quantile: float = 0.2,
) -> pd.DataFrame:
    """Turn a signal into target weights, one row at a time.

    Schemes:

    * ``rank``: weight proportional to (rank - average rank). Robust to outliers.
    * ``quantile``: equal weights in the top ``quantile`` of assets, minus equal
      weights in the bottom one. The textbook sort.
    * ``zscore``: proportional to the cross-sectional z-score, capped at +/- 3 so that
      a single extreme value cannot take over the portfolio.
    * ``signed``: proportional to the signal itself. The only scheme that is not
      dollar-neutral; for time-series signals such as ``trend``.

    With ``long_short=True``, the first three have sum(w) = 0 and sum(|w|) = gross.
    With ``long_short=False`` only the positive side is kept, rescaled so that
    sum(w) = gross. The ``signed`` scheme is not rescaled in that case: when half of the
    signals are negative, that part of the portfolio stays in cash.

    Assets with a missing signal get 0. A row with fewer than two signals, or with all
    signals equal, says nothing about relative value and gives an empty portfolio
    (except with ``signed``).
    """
    _need(gross > 0, "gross must be positive")
    _need(0 < quantile <= 0.5, "quantile must be in (0, 0.5]")
    x = signal.to_numpy(dtype=float)
    x = np.where(np.isfinite(x), x, np.nan)
    valid = ~np.isnan(x)
    count = valid.sum(axis=1, keepdims=True)

    if scheme == "signed":
        w = _scale(np.where(valid, x, 0.0), gross)
        w = w if long_short else np.maximum(w, 0.0)
        return pd.DataFrame(w, index=signal.index, columns=signal.columns)

    if scheme == "rank":
        ranks = pd.DataFrame(x).rank(axis=1).to_numpy()
        w = np.where(valid, ranks - (count + 1) / 2, 0.0)  # (n + 1) / 2 is the average rank
    elif scheme == "quantile":
        frame = pd.DataFrame(x)
        k = np.maximum(np.floor(count * quantile + 1e-9), 1)
        # Ties at the border enter together, so column order never decides who is held.
        top = frame.rank(axis=1, method="max").to_numpy() > count - k
        bottom = frame.rank(axis=1, method="min").to_numpy() <= k
        w = top.astype(float) - bottom.astype(float)
        # Ties can make legs of different sizes: give each leg the same total weight.
        w = _scale(np.maximum(w, 0.0), 1.0) - _scale(np.maximum(-w, 0.0), 1.0)
    elif scheme == "zscore":
        filled = np.where(valid, x, 0.0)
        safe_count = np.maximum(count, 1)
        dev = np.where(valid, x - filled.sum(axis=1, keepdims=True) / safe_count, 0.0)
        std = np.sqrt((dev**2).sum(axis=1, keepdims=True) / safe_count)
        # Below this level the spread between assets is rounding noise.
        noise = 1e-12 * np.abs(filled).max(axis=1, keepdims=True, initial=0.0)
        z = np.divide(dev, std, out=np.zeros_like(dev), where=std > noise)
        z = np.clip(z, -3.0, 3.0)
        # Capping breaks the zero sum, so centre again.
        w = np.where(valid, z - z.sum(axis=1, keepdims=True) / safe_count, 0.0)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")

    w = np.where(count >= 2, w, 0.0)
    if not long_short:
        w = np.maximum(w, 0.0)
    return pd.DataFrame(_scale(w, gross), index=signal.index, columns=signal.columns)


def month_ends(index: pd.DatetimeIndex) -> np.ndarray:
    """Boolean mask of the last trading day of each month found in ``index``.

    The month of the final row may be unfinished. That row counts only if it is the
    last weekday of its month, otherwise a series cut in the middle of a month would
    show a rebalancing that the complete series does not have.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("need a DatetimeIndex to find month ends")
    if len(index) == 0:
        return np.zeros(0, dtype=bool)
    following = index[1:].append(pd.DatetimeIndex([index[-1] + pd.offsets.BDay(1)]))
    return np.asarray((index.month != following.month) | (index.year != following.year))


def rebalance_monthly(weights: pd.DataFrame) -> pd.DataFrame:
    """Keep the weights of the last trading day of each month, and hold them.

    Rows before the first month end are 0. This freezes *targets*: with
    ``run_weights(..., rebalance="daily")`` the engine still trades a little each day
    to undo price drift, with ``"on_change"`` it trades once a month.
    """
    is_end = month_ends(weights.index)
    # For each day, the row number of the latest month end (0 = none yet).
    last = np.maximum.accumulate(np.where(is_end, np.arange(1, len(weights) + 1), 0))
    padded = np.vstack([np.zeros(weights.shape[1]), weights.fillna(0.0).to_numpy(dtype=float)])
    return pd.DataFrame(padded[last], index=weights.index, columns=weights.columns)


def rolling_covariance(prices: pd.DataFrame, lookback: int = 63) -> np.ndarray:
    """Annualised rolling covariance of daily returns, shape (days, assets, assets).

    Formula (the mean daily return is taken as 0, since over a few months its estimate
    is mostly noise)::

        Sigma_t = 252 / lookback * sum_{k < lookback} r_{t-k} r_{t-k}'

    NaN for the first ``lookback`` rows. For 4900 days and 30 assets this takes 35 MB.
    """
    _need(lookback >= 2, "lookback must be at least 2")
    r = _returns(prices).to_numpy(dtype=float)
    n_days, n_assets = r.shape
    out = np.full((n_days, n_assets, n_assets), np.nan)
    if n_days <= lookback:
        return out
    total = np.cumsum(r[1:, :, None] * r[1:, None, :], axis=0)  # total[k]: returns 1..k+1
    out[lookback] = total[lookback - 1]
    out[lookback + 1 :] = total[lookback:] - total[:-lookback]
    out *= TRADING_DAYS / lookback
    return out


def volatility_target(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    target: float = 0.10,
    max_leverage: float = 2.0,
    lookback: int = 63,
    covariance: np.ndarray | None = None,
) -> pd.DataFrame:
    """Scale each row so that its expected annual volatility equals ``target``.

    Formula::

        sigma_t = sqrt(w_t' Sigma_t w_t)
        scaled  = w_t * min(target / sigma_t, max_leverage / sum(|w_t|))

    Volatility is persistent, so the recent past predicts it fairly well, unlike
    returns. Using the covariance of the *current* holdings, instead of the past
    volatility of the strategy, reacts at once when the portfolio changes. The benefit
    of scaling by past variance is studied by Moreira & Muir (2017).

    Args:
        weights: unscaled target weights.
        prices: price frame with the same index and columns.
        target: annual volatility, 0.10 = 10%.
        max_leverage: cap on the gross exposure sum(|w|). Without it, a hedged book with
            a tiny estimated volatility would get an enormous position.
        lookback: days used for the covariance.
        covariance: result of ``rolling_covariance``, to share it between many calls.

    Rows without a covariance estimate yet (warm-up) are 0: the risk is unknown.
    """
    _need(target > 0 and max_leverage > 0, "target and max_leverage must be positive")
    _need(
        weights.index.equals(prices.index) and weights.columns.equals(prices.columns),
        "weights and prices must have the same index and columns",
    )
    cov = rolling_covariance(prices, lookback) if covariance is None else covariance
    w = weights.fillna(0.0).to_numpy(dtype=float)
    _need(cov.shape == (*w.shape, w.shape[1]), "covariance has the wrong shape")

    variance = np.einsum("ti,ti->t", np.einsum("ti,tij->tj", w, cov), w)
    exposure = np.abs(w).sum(axis=1)
    known = ~np.isnan(variance) & (exposure > 0)
    # Rounding can make the variance of a hedged book slightly negative.
    vol = np.sqrt(np.maximum(np.where(known, variance, 0.0), 1e-16))
    cap = np.divide(max_leverage, exposure, out=np.zeros_like(exposure), where=known)
    scale = np.where(known, np.minimum(target / vol, cap), 0.0)
    return pd.DataFrame(w * scale[:, None], index=weights.index, columns=weights.columns)
