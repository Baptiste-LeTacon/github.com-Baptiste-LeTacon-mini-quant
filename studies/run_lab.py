"""The lab study: run every zone of the package on real market data.

Usage:
    python studies/run_lab.py            # all studies, writes studies/results/lab.json
    python studies/run_lab.py zoo risk   # only some of them (the others are kept)

The choices below (universe, dates, costs, split, tests) were fixed BEFORE looking at any
result, and every variant tried is counted. Changing them after seeing the output would be
one more hidden trial, which is exactly the mistake this study measures.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from mini_quant import metrics
from mini_quant.backtest import BacktestConfig
from mini_quant.data import load_prices
from mini_quant.factors import (
    factor_regression,
    grid_metadata,
    information_coefficient,
    iter_strategy_grid,
    rebalance_monthly,
    to_weights,
    volatility_target,
)
from mini_quant.factors.library import WARMUP_DAYS
from mini_quant.fast import run_many, run_weights
from mini_quant.microstructure import (
    GlostenMilgromParams,
    MarketMakingParams,
    NewsFlow,
    compare_market_makers,
    informed_half_spread,
    signature_plot,
    simulate_glosten_milgrom,
    simulate_news_flow,
    simulate_zero_intelligence,
    spread_distribution,
)
from mini_quant.ml import (
    RidgeRegression,
    gradient_boosting,
    leakage_report,
    make_panel,
    permutation_importance,
    walk_forward_predict,
)
from mini_quant.options import black_implied_vol, calibrate_heston, implied_forward
from mini_quant.options.heston import heston_implied_vol
from mini_quant.portfolio import rebalance_weights
from mini_quant.risk import christoffersen_test, fit_garch, kupiec_test, var_exceedances
from mini_quant.risk.garch import garch_variance
from mini_quant.validation import (
    benjamini_hochberg,
    bootstrap_ci,
    deflate_best_trial,
    holm,
    probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting,
    smallest_detectable_sharpe,
    spa_test,
)

OUTPUT = Path(__file__).parent / "results" / "lab.json"

START, END = "2007-06-01", "2026-12-01"
# fmt: off
UNIVERSE = [
    "SPY", "QQQ", "IWM", "EFA", "EEM", "EWA", "EWC", "EWJ", "EWG", "EWU",
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "XLY", "XLB", "VNQ",
    "TLT", "IEF", "LQD", "HYG", "GLD", "SLV", "USO", "DBC", "FXE", "UUP",
]
# fmt: on
MULTI_ASSET = ["SPY", "EFA", "EEM", "VNQ", "TLT", "IEF", "LQD", "HYG", "GLD", "DBC"]
SPLIT = "2018-01-01"  # strategies are chosen before this date and judged after it
COSTS = BacktestConfig(commission_bps=1.0, slippage_bps=2.0)
ANNUAL = np.sqrt(metrics.TRADING_DAYS)


def excess_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Prices divided by the value of cash, so that backtest returns are above T-bills.

    A strategy must beat cash to deserve a Sharpe ratio. Dividing every price by the same
    cash index also treats shorts and idle money correctly, which subtracting the
    risk-free rate from the final returns would not.
    """
    bills = load_prices(["^IRX"], START, END)["^IRX"] / 100.0  # 13-week T-bill, annual rate
    daily = bills.reindex(prices.index).ffill().bfill() / metrics.TRADING_DAYS
    # The rate known at the close of t is earned from t to t+1.
    cash = (1.0 + daily.shift(1).fillna(0.0)).cumprod()
    return prices.div(cash, axis=0)


def thin(series: pd.Series, every: int = 5) -> dict[str, list]:
    """A lighter version of a daily curve, for the charts of the report."""
    s = series.iloc[::every]
    return {"x": [d.strftime("%Y-%m-%d") for d in s.index], "y": [round(float(v), 5) for v in s]}


def annual_sharpe(returns: pd.DataFrame) -> pd.Series:
    return returns.mean() / returns.std(ddof=1) * ANNUAL


def zoo_study() -> dict:
    """Which of 292 strategies are skill, and which are luck?"""
    prices = load_prices(UNIVERSE, START, END)
    ex = excess_prices(prices)
    # Signals see raw prices, the accounting uses excess prices.
    grid = iter_strategy_grid(prices)
    returns = run_many(ex, grid, COSTS, rebalance="on_change").iloc[WARMUP_DAYS:]
    meta = grid_metadata()
    traded = returns.std() > 0
    returns, meta = returns.loc[:, traded], meta.loc[traded]

    equal = pd.DataFrame(1.0 / len(UNIVERSE), index=prices.index, columns=prices.columns)
    benchmark = run_weights(ex, equal, COSTS).returns.reindex(returns.index)
    asset_returns = ex.pct_change().reindex(returns.index)

    def judge(sample: pd.DataFrame) -> dict:
        """Every test, from the most naive to the most demanding."""
        naive_p = pd.Series(
            {name: 1.0 - probabilistic_sharpe_ratio(sample[name]) for name in sample}
        )
        lenient = deflate_best_trial(sample)
        strict = deflate_best_trial(sample, n_trials=sample.shape[1])
        pbo = probability_of_backtest_overfitting(sample, n_splits=16)
        bench = benchmark.reindex(sample.index)
        return {
            "n_trials": sample.shape[1],
            "effective_trials": lenient.n_trials,
            "naive_significant": int((naive_p < 0.05).sum()),
            "bh_significant": int((benjamini_hochberg(naive_p) < 0.05).sum()),
            "holm_significant": int((holm(naive_p) < 0.05).sum()),
            "best": str(lenient.best_trial),
            "best_sharpe": lenient.sharpe_per_period * ANNUAL,
            "luck_bar": lenient.expected_max_sharpe_per_period * ANNUAL,
            "luck_bar_strict": strict.expected_max_sharpe_per_period * ANNUAL,
            "psr": lenient.psr,
            "dsr": lenient.dsr,
            "dsr_strict": strict.dsr,
            "pbo": pbo.pbo,
            "prob_oos_loss": pbo.prob_oos_loss,
            "pbo_is": [round(float(v * ANNUAL), 3) for v in pbo.is_sharpe_per_period[::26]],
            "pbo_oos": [round(float(v * ANNUAL), 3) for v in pbo.oos_sharpe_per_period[::26]],
            "spa_vs_cash": spa_test(sample, 0.0, n_boot=1000, rng=0).p_value,
            "spa_vs_benchmark": spa_test(sample, bench, n_boot=1000, rng=0).p_value,
        }

    train, test = returns.loc[: pd.Timestamp(SPLIT)], returns.loc[pd.Timestamp(SPLIT) :]
    s_train, s_test = annual_sharpe(train), annual_sharpe(test)
    chosen = s_train.idxmax()
    market = asset_returns[["SPY", "TLT", "GLD", "DBC"]]
    families = {}
    for (family, long_short), names in meta.groupby(["family", "long_short"]).groups.items():
        key = f"{family}|{'ls' if long_short else 'lo'}"
        families[key] = {
            "n": len(names),
            "median": float(annual_sharpe(returns[names]).median()),
            "best": float(annual_sharpe(returns[names]).max()),
        }

    def regression(name: str, sample: pd.DataFrame) -> dict:
        r = factor_regression(sample[name], market.reindex(sample.index))
        return {
            "alpha": r.alpha,
            "alpha_t": r.alpha_t,
            "r2": r.r2,
            "betas": {k: round(float(v), 3) for k, v in r.betas.items()},
        }

    def against_market() -> dict:
        """Beating cash is easy when markets rise. What is left beyond holding all 30 ETFs?"""
        fits = {name: factor_regression(returns[name], benchmark) for name in returns}
        t = pd.Series({name: fit.alpha_t for name, fit in fits.items()})
        p = pd.Series(stats.norm.sf(t), index=t.index)
        best = p.idxmin()
        return {
            "naive_significant": int((p < 0.05).sum()),
            "bh_significant": int((benjamini_hochberg(p) < 0.05).sum()),
            "holm_significant": int((holm(p) < 0.05).sum()),
            "best": str(best),
            "best_alpha": fits[best].alpha,
            "best_alpha_t": float(t[best]),
            "best_holm_p": float(holm(p).min()),
        }

    # Added after the first results were known: what could this study have seen at all?
    cash_p = pd.Series({n: 1.0 - probabilistic_sharpe_ratio(returns[n]) for n in returns})
    size = returns.shape
    power = {
        "needed_one": smallest_detectable_sharpe(size[0]) * ANNUAL,
        "needed_all": smallest_detectable_sharpe(*size) * ANNUAL,
        "true_all_80": smallest_detectable_sharpe(*size, power=0.8) * ANNUAL,
        "naive_long_only": int((cash_p[~meta["long_short"]] < 0.05).sum()),
        "naive_long_short": int((cash_p[meta["long_short"]] < 0.05).sum()),
        "n_long_only": int((~meta["long_short"]).sum()),
        "n_long_short": int(meta["long_short"].sum()),
    }

    top10 = s_train.nlargest(10).index
    full = judge(returns)
    return {
        "period": [str(returns.index[0].date()), str(returns.index[-1].date())],
        "split": SPLIT,
        "full": full,
        "train": judge(train),
        "power": power,
        "against_market": against_market(),
        "chosen": chosen,
        "chosen_train": float(s_train[chosen]),
        "chosen_test": float(s_test[chosen]),
        "chosen_regression_test": regression(chosen, test),
        "best_regression_full": regression(full["best"], returns),
        "top10_train": float(s_train[top10].mean()),
        "top10_test": float(s_test[top10].mean()),
        "benchmark_train": metrics.sharpe_ratio(benchmark.loc[: pd.Timestamp(SPLIT)]),
        "benchmark_test": metrics.sharpe_ratio(benchmark.loc[pd.Timestamp(SPLIT) :]),
        "benchmark_full": metrics.sharpe_ratio(benchmark),
        "rank_correlation": float(s_train.corr(s_test, method="spearman")),
        "share_beating_benchmark_test": float(
            (s_test > metrics.sharpe_ratio(benchmark.loc[pd.Timestamp(SPLIT) :])).mean()
        ),
        "strategies": [
            {
                "name": n,
                "family": meta.at[n, "family"],
                "ls": bool(meta.at[n, "long_short"]),
                "train": round(float(s_train[n]), 3),
                "test": round(float(s_test[n]), 3),
                "full": round(float(v), 3),
            }
            for n, v in annual_sharpe(returns).items()
        ],
        "families": families,
        "equity_chosen": thin((1 + returns[chosen]).cumprod()),
        "equity_benchmark": thin((1 + benchmark).cumprod()),
    }


def ml_study() -> dict:
    """Does machine learning find what the 292 simple strategies did not?"""
    prices = load_prices(UNIVERSE, START, END)
    ex = excess_prices(prices)
    panel = make_panel(prices, horizon=21)
    models = {"ridge": RidgeRegression, "boosting": gradient_boosting}

    # 1. The same two models scored with three cross-validations, plus a boosting with no
    #    restraint, the kind that a "let the machine decide" approach would use.
    big = {"max_depth": None, "max_leaf_nodes": 63, "min_samples_leaf": 20, "max_iter": 200}
    candidates = models | {"big_boosting": lambda: gradient_boosting(**big)}
    leakage = {name: vars(leakage_report(panel, make)) for name, make in candidates.items()}
    # The control: prices without any predictability. Whatever is found there is the leak.
    noise = np.random.default_rng(0).normal(0, 0.012, prices.shape)
    fake = pd.DataFrame(100 * np.exp(noise.cumsum(axis=0)), prices.index, prices.columns)
    leakage_noise = vars(leakage_report(make_panel(fake), candidates["big_boosting"]))

    # 2. Walk-forward signals, packaged in the same ways as the strategy zoo.
    weights, signals, importance = {}, {}, {}
    for name, make in models.items():
        wf = walk_forward_predict(panel, make)
        ic = information_coefficient(wf.signal, prices, horizon=21)
        signals[name] = {"ic": ic.mean, "ic_t": ic.t_stat, "n_models": len(wf.models)}
        # Importance on the dates after the training window of the last model but two.
        k = len(wf.models) - 3
        rows = np.flatnonzero(panel.labelled & (panel.dates >= wf.refits["refit"].iloc[k]))
        drops = permutation_importance(panel, wf.models[k], rows)
        importance[name] = {f: round(float(v), 4) for f, v in drops.items()}
        for scheme in ("rank", "quantile"):
            for long_short in (True, False):
                raw = to_weights(wf.signal, scheme, long_short)
                for vol_target in (False, True):
                    w = volatility_target(raw, prices) if vol_target else raw
                    side, tag = "ls" if long_short else "lo", "vt" if vol_target else "raw"
                    weights[f"{name}|{scheme}|{side}|{tag}"] = rebalance_monthly(w)
        first = wf.signal.first_valid_index()
    # The first full month after the first prediction.
    start = first + pd.Timedelta(days=32)
    ml = run_many(ex, weights, COSTS, rebalance="on_change").loc[start:]
    zoo = run_many(ex, iter_strategy_grid(prices), COSTS, rebalance="on_change").loc[start:]
    zoo = zoo.loc[:, zoo.std() > 0]
    everything = pd.concat([zoo, ml], axis=1)
    equal = pd.DataFrame(1.0 / len(UNIVERSE), index=prices.index, columns=prices.columns)
    benchmark = run_weights(ex, equal, COSTS).returns.loc[start:]

    sharpe = annual_sharpe(ml)
    best = sharpe.idxmax()
    # The ML variants are new attempts, so they are added to the 292 older ones.
    lenient = deflate_best_trial(everything)
    bar = lenient.expected_max_sharpe_per_period
    market = ex.pct_change()[["SPY", "TLT", "GLD", "DBC"]].reindex(ml.index)
    reg = factor_regression(ml[best], market)
    return {
        "period": [str(ml.index[0].date()), str(ml.index[-1].date())],
        "n_trials": everything.shape[1],
        "leakage": leakage,
        "leakage_noise": leakage_noise,
        "signals": signals,
        "importance": importance,
        "variants": {k: round(float(v), 3) for k, v in sharpe.items()},
        "best": best,
        "best_sharpe": float(sharpe[best]),
        "benchmark_sharpe": metrics.sharpe_ratio(benchmark),
        "zoo_median_sharpe": float(annual_sharpe(zoo).median()),
        "zoo_best_sharpe": float(annual_sharpe(zoo).max()),
        "luck_bar": bar * ANNUAL,
        "best_ml_dsr": probabilistic_sharpe_ratio(ml[best], bar),
        "spa_vs_benchmark": spa_test(ml, benchmark, n_boot=1000, rng=0).p_value,
        "best_alpha": reg.alpha,
        "best_alpha_t": reg.alpha_t,
        "equity_best": thin((1 + ml[best]).cumprod()),
        "equity_benchmark": thin((1 + benchmark).cumprod()),
    }


def news_study() -> dict:
    """What do better informed traders cost to a market maker, and to everyone else?"""
    p = MarketMakingParams(dt=0.001)
    curve = []
    for rate in (0, 10, 20, 30, 40, 60, 80, 100):
        news = NewsFlow(rate, 2.0)
        row: dict[str, float] = {"rate": rate}
        for label, aware in (("aware", True), ("naive", False)):
            r = simulate_news_flow(p, news, aware, n_paths=5000, rng=np.random.default_rng(0))
            row |= {f"{label}_mean": float(r.pnl.mean()), f"{label}_std": float(r.pnl.std())}
            row[f"{label}_markout"] = r.markout
        row["half_spread"] = informed_half_spread(p.k, p.arrival_rate, news)
        curve.append({k: round(float(v), 3) for k, v in row.items()})
    gm = simulate_glosten_milgrom(GlostenMilgromParams(), 80, 5000, np.random.default_rng(0))
    up = np.flatnonzero(gm.value == 101.0)[0]
    return {
        "jump": 2.0,
        "curve": curve,
        "glosten_milgrom": {
            "bid": [round(float(v), 3) for v in gm.bid[up]],
            "ask": [round(float(v), 3) for v in gm.ask[up]],
            "value": 101.0,
            "mean_spread": [round(float(v), 4) for v in gm.spread.mean(axis=0)],
        },
    }


def allocation_study() -> dict:
    """Do sophisticated allocation methods beat equal weights?"""
    prices = load_prices(UNIVERSE, START, END)[MULTI_ASSET]
    ex = excess_prices(prices)
    methods = ["equal_weight", "inverse_volatility", "min_variance", "max_sharpe"]
    methods += ["risk_parity", "hrp"]
    results = {}
    for method in methods:
        cap = 0.35 if method in ("min_variance", "max_sharpe") else 1.0
        w = rebalance_weights(prices, method, max_weight=cap)
        # "daily", because an equal-weight target never changes: with "on_change" it would
        # be bought once and then drift, i.e. silently become buy and hold.
        results[method] = run_weights(ex, w, COSTS, rebalance="daily")
    # Every method starts once all of them hold a portfolio.
    first = prices.index[280]
    rets = pd.DataFrame({m: r.returns.loc[first:] for m, r in results.items()})

    out = {}
    for method in methods:
        ci = bootstrap_ci(rets[method], metrics.sharpe_ratio, n_boot=1000, rng=0)
        diff = bootstrap_ci(
            rets[[method, "equal_weight"]],
            lambda x: metrics.sharpe_ratio(x[:, 0]) - metrics.sharpe_ratio(x[:, 1]),
            n_boot=1000,
            rng=0,
        )
        equity = (1 + rets[method]).cumprod()
        out[method] = {
            "sharpe": ci.estimate,
            "ci": [ci.lower, ci.upper],
            "diff_ci": [diff.lower, diff.upper],
            "cagr": metrics.cagr(equity),
            "vol": float(rets[method].std() * ANNUAL),
            "max_drawdown": metrics.max_drawdown(equity),
            "turnover_year": float(results[method].turnover.loc[first:].mean() * 252),
            "equity": thin(equity),
        }
    return {
        "assets": MULTI_ASSET,
        "period": [str(first.date()), str(prices.index[-1].date())],
        "methods": out,
    }


def risk_study(level: float = 0.99, window: int = 1000, refit: int = 63) -> dict:
    """Three 1-day VaR forecasts on SPY, judged on the days that followed."""
    r = load_prices(["SPY"], START, END)["SPY"].pct_change().dropna()
    x = r.to_numpy()
    forecasts = {name: np.full(len(r), np.nan) for name in ("gaussian", "historical", "garch_fhs")}
    for start in range(window, len(r), refit):
        # Parameters come from the past window only and are kept for `refit` days.
        past = x[start - window : start]
        fit = fit_garch(past)
        stop = min(start + refit, len(r))
        sigma = np.sqrt(garch_variance(x[start - window : stop], fit.params))
        shocks = (past - fit.params.mu) / sigma[:window]
        q = np.quantile(shocks, 1 - level)
        # sigma[i] uses returns up to i - 1: a true one-day-ahead forecast.
        forecasts["garch_fhs"][start:stop] = -(fit.params.mu + sigma[window:-1] * q)
    roll = r.shift(1).rolling(window)  # shift: the forecast for t never sees the return of t
    forecasts["gaussian"] = (2.3263478740408408 * roll.std() - roll.mean()).to_numpy()
    forecasts["historical"] = -roll.quantile(1 - level).to_numpy()

    out = {}
    valid = r.index[window + 1 :]
    for name, values in forecasts.items():
        var = pd.Series(values, index=r.index).loc[valid]
        hits = var_exceedances(r, var)
        ch = christoffersen_test(hits, level)
        out[name] = {
            "rate": float(hits.mean()),
            "n_hits": int(hits.sum()),
            "kupiec_p": kupiec_test(hits, level).p_value,
            "independence_p": ch.independence.p_value,
            "conditional_p": ch.conditional_coverage.p_value,
            "var": thin(var),
        }
    return {
        "level": level,
        "n_days": len(valid),
        "expected_hits": (1 - level) * len(valid),
        "models": out,
        "returns": thin(r.loc[valid]),
        # Exceedances are too rare to survive thinning, so list them all.
        "worst": {str(d.date()): round(float(v), 4) for d, v in r.loc[valid].nsmallest(10).items()},
    }


def options_study() -> dict:
    """Calibrate Heston to today's SPY option chain (needs a live download)."""
    import yfinance as yf

    ticker = yf.Ticker("SPY")
    now = pd.Timestamp.now(tz="America/New_York")
    expiries = pd.Series(
        {e: (pd.Timestamp(e) - now.tz_localize(None)).days for e in ticker.options}, dtype=float
    )
    expiries = expiries[(expiries >= 20) & (expiries <= 550)]
    if expiries.empty:
        raise RuntimeError("Yahoo returned no option chain (often a rate limit): try again later")
    wanted = np.geomspace(max(expiries.min(), 25), expiries.max(), 8)
    chosen = sorted({(expiries - d).abs().idxmin() for d in wanted})

    frames = []
    for expiry in chosen:
        chain = ticker.option_chain(expiry)
        sides = {}
        for kind, table in (("call", chain.calls), ("put", chain.puts)):
            t = table.set_index("strike")[["bid", "ask", "openInterest"]]
            sides[kind] = t[(t["bid"] > 0.05) & (t["ask"] > t["bid"])]
        mid = {k: (v["bid"] + v["ask"]) / 2 for k, v in sides.items()}
        both = pd.concat(mid, axis=1).dropna()
        close = pd.Timestamp(expiry) + pd.Timedelta(hours=16)
        maturity = (close - now.tz_localize(None)).total_seconds() / (365 * 86400)
        fit = implied_forward(both.index, both["call"], both["put"])
        for kind, table in sides.items():
            otm = table.index >= fit.forward if kind == "call" else table.index < fit.forward
            t = table[otm]
            m = (t["bid"] + t["ask"]) / 2
            # Wide quotes say little about the price.
            m = m[(t["ask"] - t["bid"]) / m < 0.10]
            frames.append(
                pd.DataFrame(
                    {
                        "strike": m.index.to_numpy(dtype=float),
                        "price": m.to_numpy(),
                        "kind": kind,
                        "maturity": maturity,
                        "forward": fit.forward,
                        "discount": fit.discount,
                        "expiry": expiry,
                    }
                )
            )
    q = pd.concat(frames, ignore_index=True)
    q["iv"] = black_implied_vol(
        q["price"], q["forward"], q["strike"], q["maturity"], q["discount"], q["kind"].to_numpy()
    )
    # Moneyness in standard deviations: the same relative strike range for every expiry.
    z = np.log(q["strike"] / q["forward"]) / (0.18 * np.sqrt(q["maturity"]))
    q = q[q["iv"].notna() & z.between(-2.5, 1.5)]
    # At most 25 strikes per expiry, evenly spaced, so that no expiry dominates the fit.
    q = pd.concat(
        g.sort_values("strike").iloc[np.unique(np.linspace(0, len(g) - 1, 25).astype(int))]
        for _, g in q.groupby("expiry")
    ).reset_index(drop=True)

    fit = calibrate_heston(q)
    smiles = []
    for expiry, g in fit.fitted.groupby("expiry"):
        grid = np.linspace(g["strike"].min(), g["strike"].max(), 40)
        f, t = g["forward"].iloc[0], g["maturity"].iloc[0]
        smiles.append(
            {
                "expiry": expiry,
                "maturity": float(t),
                "k": [round(float(v), 4) for v in g["strike"] / f],
                "iv": [round(float(v), 5) for v in g["market_iv"]],
                "model_k": [round(float(v), 4) for v in grid / f],
                "model_iv": [
                    round(float(v), 5) for v in heston_implied_vol(fit.params, f, grid, t)
                ],
                "rmse": float(np.sqrt((g["error"] ** 2).mean())),
            }
        )
    p = fit.params
    return {
        "as_of": now.strftime("%Y-%m-%d %H:%M %Z"),
        "n_quotes": len(q),
        "params": {k: getattr(p, k) for k in ("kappa", "theta", "xi", "rho", "v0")},
        "feller": bool(p.feller),
        "rmse_vol_points": fit.rmse,
        "at_bounds": list(fit.at_bounds),
        "converged": bool(fit.converged),
        "smiles": smiles,
    }


def micro_study() -> dict:
    """Avellaneda-Stoikov market making against a naive maker, and a simulated book."""

    def clean(v: float) -> float | None:
        return round(float(v), 3) if np.isfinite(v) else None  # JSON has no NaN

    out = {}
    for name, r in compare_market_makers(n_paths=20_000, seed=0).items():
        counts, edges = np.histogram(r.pnl, bins=np.arange(-20, 141, 4))
        e = r.example
        out[name] = {
            "mean": float(r.pnl.mean()),
            "std": float(r.pnl.std()),
            "p05": float(np.quantile(r.pnl, 0.05)),
            "inventory_std": float(r.final_inventory.std()),
            "spread": float(r.average_spread),
            "hist": [int(c) for c in counts],
            "edges": [float(v) for v in edges],
            "example": {c: [clean(v) for v in e[c]] for c in e},
        }
    # A book fed by pure chance: no trader in it has any idea, yet it has a spread and depth.
    flow = simulate_zero_intelligence(horizon=5000.0, rng=np.random.default_rng(0))
    quotes = flow.quotes.iloc[50:]  # drop the filling-up phase
    spread = spread_distribution(quotes["spread"])
    signature = signature_plot(quotes["mid"].dropna())
    return {
        "makers": out,
        "book": {
            "events": flow.n_limit + flow.n_market + flow.n_cancel,
            "spread": {str(int(k)): round(float(v), 4) for k, v in spread.items()},
            "signature": {str(k): round(float(v), 4) for k, v in signature.items()},
        },
    }


STUDIES: dict[str, Callable[[], dict]] = {
    "zoo": zoo_study,
    "ml": ml_study,
    "news": news_study,
    "allocation": allocation_study,
    "risk": risk_study,
    "options": options_study,
    "micro": micro_study,
}


def main(names: list[str]) -> None:
    unknown = set(names) - set(STUDIES)
    if unknown:
        raise SystemExit(f"unknown studies: {sorted(unknown)}; choose from {list(STUDIES)}")
    results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    for name in names or STUDIES:
        t0 = time.perf_counter()
        results[name] = STUDIES[name]()
        print(f"{name}: {time.perf_counter() - t0:.1f}s", flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(results, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1:])
