"""Mean-variance and risk-based portfolio optimisers.

All functions return a Series of weights that sum to 1. Expected returns and the
covariance must use the same period (both daily or both annual).

``bounds`` is one ``(low, high)`` pair for every asset, or a list with one pair per
asset. The default (0, 1) is long-only. ``None`` removes the bounds, and then the
answer is a closed form (Markowitz, 1952; Merton, 1972) instead of a numerical search.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from mini_quant.portfolio._inputs import (
    as_covariance,
    as_vector,
    correlation_from,
    require_positive_definite,
)

Bounds = tuple[float, float] | Sequence[tuple[float, float]] | None
Matrix = pd.DataFrame | np.ndarray
Vector = pd.Series | np.ndarray | list[float]

LONG_ONLY = (0.0, 1.0)


class NoPositiveExcessReturnError(ValueError):
    """No allowed portfolio beats the risk-free rate, so no Sharpe ratio is worth maximising."""


# --------------------------------------------------------------------------------------
# Mean-variance family
# --------------------------------------------------------------------------------------


def min_variance(cov: Matrix, bounds: Bounds = LONG_ONLY) -> pd.Series:
    """Fully invested portfolio with the lowest variance.

    Closed form without bounds::

        w = inv(Sigma) 1 / (1' inv(Sigma) 1)
    """
    s, labels = as_covariance(cov)
    return _mean_variance(np.zeros(len(s)), s, labels, bounds)


def mean_variance(
    expected_returns: Vector,
    cov: Matrix,
    risk_aversion: float = 1.0,
    bounds: Bounds = LONG_ONLY,
) -> pd.Series:
    """Portfolio with the best trade-off between return and variance.

    Formula::

        max_w  w' mu - risk_aversion / 2 * w' Sigma w     with sum(w) = 1

    A large risk aversion gives the minimum variance portfolio; a small one chases
    the highest expected return.
    """
    if not risk_aversion > 0 or not np.isfinite(risk_aversion):
        raise ValueError("risk_aversion must be positive")
    s, labels = as_covariance(cov)
    mu = as_vector(expected_returns, labels, "expected_returns")
    # Dividing the objective by risk_aversion leaves the solution unchanged.
    return _mean_variance(mu / risk_aversion, s, labels, bounds)


def max_sharpe(
    expected_returns: Vector,
    cov: Matrix,
    risk_free: float = 0.0,
    bounds: Bounds = LONG_ONLY,
) -> pd.Series:
    """Tangency portfolio: the highest Sharpe ratio (w'mu - rf) / sqrt(w' Sigma w).

    Closed form without bounds::

        w proportional to inv(Sigma) (mu - rf)

    With bounds, the ratio is not concave, but it does not change when w is rescaled.
    We can therefore fix the excess return to 1 and minimise the variance, a convex
    problem with a single minimum, then rescale (Cornuejols & Tutuncu, 2006)::

        min_y  y' Sigma y    with  (mu - rf)' y = 1,  low * sum(y) <= y <= high * sum(y)
        w = y / sum(y)

    Args:
        expected_returns: expected return per period of each asset.
        cov: covariance for the same period.
        risk_free: risk-free rate *per period* (unlike ``metrics.sharpe_ratio``, which
            takes an annual one), since it is compared with ``expected_returns``.
        bounds: see the module docstring.

    Raises:
        NoPositiveExcessReturnError: when no portfolio within the bounds earns more
            than ``risk_free``; without bounds, when the minimum variance portfolio does
            not (the maximum is then never reached, only approached with huge weights).
    """
    s, labels = as_covariance(cov)
    excess = as_vector(expected_returns, labels, "expected_returns") - risk_free
    box = _parse_bounds(bounds, len(s))

    if box is None:
        require_positive_definite(s)
        raw = np.linalg.solve(s, excess)
        if raw.sum() <= 1e-12 * np.abs(raw).sum():
            raise NoPositiveExcessReturnError(
                "the minimum variance portfolio does not beat the risk-free rate"
            )
        return pd.Series(raw / raw.sum(), index=labels)

    low, high = box
    best = _highest_return(excess, low, high)
    if excess @ best <= 0:
        raise NoPositiveExcessReturnError("no allowed portfolio beats the risk-free rate")

    # Work in units where the numbers are close to 1: daily variances near 1e-4 would
    # otherwise make the solver believe that it has already converged.
    e = excess / (excess @ best)
    n = len(s)
    total = np.ones((n, n))  # total @ y is sum(y) repeated n times
    y = _solve_qp(
        s / np.diag(s).mean(),
        np.zeros(n),
        a_eq=e[None, :],
        b_eq=np.ones(1),
        start=best,
        a_ge=np.vstack([np.eye(n) - low[:, None] * total, high[:, None] * total - np.eye(n)]),
    )
    return pd.Series(np.clip(y / y.sum(), low, high), index=labels)


def efficient_frontier(
    expected_returns: Vector,
    cov: Matrix,
    n_points: int = 25,
    bounds: Bounds = LONG_ONLY,
    max_return: float | None = None,
) -> pd.DataFrame:
    """Lowest-variance portfolio for a range of target returns (Markowitz, 1952).

    Targets go from the return of the minimum variance portfolio up to ``max_return``.
    Portfolios below that range are dominated, so they are not on the frontier.

    Args:
        expected_returns: expected return per period of each asset.
        cov: covariance for the same period.
        n_points: number of portfolios.
        bounds: see the module docstring.
        max_return: last target. Default: the highest return allowed by the bounds, or
            the best single asset's return without bounds (there is no maximum then).

    Returns:
        One row per portfolio, with a ``return`` and a ``volatility`` column, then one
        weight column per asset.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    s, labels = as_covariance(cov)
    mu = as_vector(expected_returns, labels, "expected_returns")
    box = _parse_bounds(bounds, len(s))
    ones = np.ones(len(s))

    safest = min_variance(cov, bounds).to_numpy()
    richest = None if box is None else _highest_return(mu, *box)
    ceiling = float(mu.max() if richest is None else mu @ richest)
    top = ceiling if max_return is None else float(max_return)
    scale = np.abs(mu).max()
    if top < mu @ safest - 1e-9 * scale:
        raise ValueError("max_return is below the return of the minimum variance portfolio")
    if richest is not None and top > ceiling + 1e-9 * scale:
        raise ValueError(f"max_return cannot exceed {ceiling:.6g} with these bounds")

    span = top - mu @ safest
    rows = []
    for step in np.linspace(0.0, 1.0, n_points):
        if step == 0.0 or span <= 1e-9 * scale:
            w = safest  # equal expected returns: the frontier is a single point
        elif box is None:
            # First-order conditions with two equality constraints: a linear system.
            a = np.vstack([ones, mu])
            half = np.linalg.solve(s, a.T)
            w = half @ np.linalg.solve(a @ half, np.array([1.0, mu @ safest + step * span]))
        else:
            # A mix of the two end portfolios is allowed and has exactly the right return.
            reach = step * span / (ceiling - mu @ safest)
            mix = safest + min(reach, 1.0) * (richest - safest)
            # Centre and rescale mu so that this constraint is not almost parallel to
            # sum(w) = 1, and not invisible next to it either.
            centred = mu - mu.mean()
            centred = centred / np.abs(centred).max()
            w = _solve_qp(
                s / np.diag(s).mean(),
                np.zeros(len(s)),
                a_eq=np.vstack([ones, centred]),
                b_eq=np.array([1.0, centred @ mix]),
                start=mix,
                box=box,
            )
        rows.append([mu @ w, np.sqrt(w @ s @ w), *w])
    columns = pd.Index(["return", "volatility", *labels])
    return pd.DataFrame(rows, columns=columns)


# --------------------------------------------------------------------------------------
# Risk-based family: no expected returns needed
# --------------------------------------------------------------------------------------


def inverse_volatility(cov: Matrix) -> pd.Series:
    """Weights proportional to 1 / volatility. Ignores correlations entirely."""
    s, labels = as_covariance(cov)
    w = 1.0 / np.sqrt(np.diag(s))
    return pd.Series(w / w.sum(), index=labels)


def risk_contributions(weights: Vector, cov: Matrix, relative: bool = False) -> pd.Series:
    """Share of the portfolio volatility due to each asset.

    Formula::

        RC_i = w_i * (Sigma w)_i / sqrt(w' Sigma w)

    Volatility is homogeneous of degree 1 in the weights, so by Euler's theorem the
    contributions add up exactly to the portfolio volatility (to 1 if ``relative``).
    A negative contribution marks a hedge.
    """
    s, labels = as_covariance(cov)
    w = as_vector(weights, labels, "weights")
    marginal = s @ w
    variance = float(w @ marginal)
    if variance <= 0:
        raise ValueError("a portfolio without risk has no risk contributions")
    contributions = w * marginal / (variance if relative else np.sqrt(variance))
    return pd.Series(contributions, index=labels)


def risk_budgeting(cov: Matrix, budgets: Vector | None = None) -> pd.Series:
    """Long-only portfolio whose risk contributions match the given budgets.

    Default budgets are equal: the Equal Risk Contribution portfolio of Maillard,
    Roncalli & Teiletche (2010), "The Properties of Equally Weighted Risk Contribution
    Portfolios".

    We solve the convex problem of Spinu (2013), "An Algorithm for Computing Risk
    Parity Weights"::

        min_{x > 0}  1/2 x' C x - sum_i b_i ln(x_i)

    Its gradient is zero when x_i (C x)_i = b_i, which is exactly the budget condition.
    The logarithm keeps x positive and makes the solution unique, whereas matching the
    contributions by least squares may stop in a local minimum. C is the correlation
    matrix: dividing x by the volatilities afterwards gives the same portfolio, and the
    problem is much better scaled. Solved by Newton's method.

    Args:
        cov: covariance matrix.
        budgets: positive share of risk per asset, rescaled to sum to 1.
    """
    s, labels = as_covariance(cov)
    n = len(s)
    b = np.full(n, 1.0 / n) if budgets is None else as_vector(budgets, labels, "budgets")
    if (b <= 0).any():
        raise ValueError("risk budgets must be strictly positive")
    b = b / b.sum()
    corr, vol = correlation_from(s)

    def objective(x: np.ndarray) -> float:
        return 0.5 * x @ corr @ x - b @ np.log(x)

    x = np.sqrt(b)  # exact solution when correlations are zero
    for _ in range(200):
        gradient = corr @ x - b / x
        if np.max(np.abs(x * gradient) / b) < 1e-11:
            w = x / vol
            return pd.Series(w / w.sum(), index=labels)
        hessian = corr + np.diag(b / x**2)
        direction = -np.linalg.solve(hessian, gradient)
        slope = gradient @ direction

        # Never step outside x > 0.
        shrinking = direction < 0
        limit = np.min(-x[shrinking] / direction[shrinking]) if shrinking.any() else np.inf
        step = min(1.0, 0.99 * limit)
        # Backtrack far from the solution. Close to it the objective is flat to rounding
        # error, so comparing values is meaningless, but full Newton steps are safe.
        if -slope > 1e-10:
            start = objective(x)
            while objective(x + step * direction) > start + 1e-4 * step * slope:
                step *= 0.5
        x = x + step * direction
    raise RuntimeError("risk budgeting did not converge; is the covariance positive definite?")


def equal_risk_contribution(cov: Matrix) -> pd.Series:
    """Risk parity: every asset contributes the same risk. See ``risk_budgeting``."""
    return risk_budgeting(cov)


# --------------------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------------------


def _parse_bounds(bounds: Bounds, n: int) -> tuple[np.ndarray, np.ndarray] | None:
    if bounds is None:
        return None
    pairs = np.asarray(bounds, dtype=float)
    if pairs.shape == (2,):
        pairs = np.tile(pairs, (n, 1))
    if pairs.shape != (n, 2) or not np.isfinite(pairs).all():
        raise ValueError("bounds must be a finite (low, high) pair, or one pair per asset")
    low, high = pairs[:, 0], pairs[:, 1]
    if (low > high).any():
        raise ValueError("every lower bound must be at most its upper bound")
    if low.sum() > 1 + 1e-12 or high.sum() < 1 - 1e-12:
        raise ValueError("no portfolio within these bounds has weights summing to 1")
    return low, high


def _highest_return(mu: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Allowed portfolio with the highest return: fill the best assets first."""
    w = low.copy()
    left = 1.0 - low.sum()
    for i in np.argsort(-mu, kind="stable"):
        added = min(high[i] - low[i], max(left, 0.0))
        w[i] += added
        left -= added
    return w


def _mean_variance(tilt: np.ndarray, s: np.ndarray, labels: pd.Index, bounds: Bounds) -> pd.Series:
    """Minimise 1/2 w' S w - tilt' w with sum(w) = 1."""
    box = _parse_bounds(bounds, len(s))
    ones = np.ones(len(s))
    if box is None:
        require_positive_definite(s)
        # Lagrangian: S w = tilt + nu * 1, with nu chosen so that the weights sum to 1.
        a, b = np.linalg.solve(s, np.column_stack([tilt, ones])).T
        return pd.Series(a + (1.0 - a.sum()) / b.sum() * b, index=labels)

    low, high = box
    room = (high - low).sum()
    # Allowed starting point: go from the lower towards the upper bounds until invested.
    start = low + (high - low) * ((1.0 - low.sum()) / room if room > 0 else 0.0)
    scale = np.diag(s).mean()
    w = _solve_qp(
        s / scale, tilt / scale, a_eq=ones[None, :], b_eq=np.ones(1), start=start, box=box
    )
    return pd.Series(w, index=labels)


def _solve_qp(
    p: np.ndarray,
    q: np.ndarray,
    a_eq: np.ndarray,
    b_eq: np.ndarray,
    start: np.ndarray,
    box: tuple[np.ndarray, np.ndarray] | None = None,
    a_ge: np.ndarray | None = None,
) -> np.ndarray:
    """Minimise 1/2 x'Px - q'x with a_eq x = b_eq, a_ge x >= 0 and a box, by SLSQP."""
    # A huge linear term would make the stopping rule meaningless; rescale to order 1.
    size = max(1.0, float(np.abs(q).max()))
    p, q = p / size, q / size

    def objective(x: np.ndarray) -> float:
        return float(0.5 * x @ p @ x - q @ x)

    def gradient(x: np.ndarray) -> np.ndarray:
        return p @ x - q

    constraints = [{"type": "eq", "fun": lambda x: a_eq @ x - b_eq, "jac": lambda x: a_eq}]
    if a_ge is not None:
        constraints.append({"type": "ineq", "fun": lambda x: a_ge @ x, "jac": lambda x: a_ge})
    pairs = None if box is None else list(zip(*box, strict=True))
    result = minimize(
        objective,
        start,
        jac=gradient,
        method="SLSQP",
        bounds=pairs,
        constraints=constraints,
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    x = result.x if box is None else np.clip(result.x, *box)

    # With such a tight tolerance SLSQP sometimes reports a failed line search although it
    # sits on the solution. For a convex problem optimality can be certified: over the
    # allowed set, f(x) - f(best) <= max_z gradient(x)' (x - z), a linear program.
    if not result.success:
        g = gradient(x)
        lp = linprog(
            g,
            A_ub=None if a_ge is None else -a_ge,
            b_ub=None if a_ge is None else np.zeros(len(a_ge)),
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=(None, None) if pairs is None else pairs,
        )
        feasible = np.abs(a_eq @ x - b_eq).max() < 1e-8
        if not (feasible and lp.status == 0 and g @ x - lp.fun < 1e-8):
            raise RuntimeError(f"the optimiser did not converge: {result.message}")
    return x
