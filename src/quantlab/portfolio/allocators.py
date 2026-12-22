"""Long-only allocators: covariance (+ optional risk budgets) -> weights summing to 1.

  equal               1/N
  inverse_vol         w ~ 1/sigma (ignores correlation)
  risk_parity         equal (or budgeted) risk contribution, correlation-aware (ERC)
  min_variance        lowest predicted variance, long-only, capped
  max_diversification maximise (w . sigma) / sqrt(w' S w), long-only, capped
  hrp                 hierarchical risk parity (Lopez de Prado 2016): cluster by correlation,
                      split risk top-down; no matrix inversion, so robust to noisy estimates
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def cap_weights(w: np.ndarray, max_weight: float | None) -> np.ndarray:
    """Cap each weight and redistribute the excess pro rata to the uncapped names."""
    w = np.asarray(w, float).copy()
    w = w / w.sum()
    if not max_weight or max_weight * len(w) < 1 - 1e-12:
        return w if not max_weight else np.full(len(w), 1 / len(w))  # infeasible cap -> equal
    for _ in range(len(w)):
        over = w > max_weight + 1e-12
        if not over.any():
            break
        excess = (w[over] - max_weight).sum()
        w[over] = max_weight
        free = ~over & (w < max_weight)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w


def equal(cov: np.ndarray, **_) -> np.ndarray:
    return np.full(cov.shape[0], 1 / cov.shape[0])


def inverse_vol(cov: np.ndarray, **_) -> np.ndarray:
    iv = 1 / np.sqrt(np.diag(cov))
    return iv / iv.sum()


def risk_parity(cov: np.ndarray, budgets: np.ndarray | None = None, tol: float = 1e-10,
                max_iter: int = 500, **_) -> np.ndarray:
    """Risk budgeting by cyclical coordinate descent (Griveau-Billion, Richard & Roncalli 2013).

    Each asset's risk contribution w_i (S w)_i / (w' S w) ends up equal to its budget b_i.
    """
    k = cov.shape[0]
    b = np.full(k, 1 / k) if budgets is None else np.asarray(budgets, float) / np.sum(budgets)
    sig = np.sqrt(np.diag(cov))
    x = 1 / sig / np.sum(1 / sig)
    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(k):
            others = cov[i] @ x - cov[i, i] * x[i]
            x[i] = (-others + np.sqrt(others ** 2 + 4 * cov[i, i] * b[i])) / (2 * cov[i, i])
        if np.max(np.abs(x - x_old)) < tol * np.max(np.abs(x)):
            break
    return x / x.sum()


def _long_only_opt(objective, k: int, max_weight: float | None) -> np.ndarray:
    ub = max_weight if max_weight and max_weight * k >= 1 else 1.0
    res = minimize(objective, np.full(k, 1 / k), method="SLSQP", bounds=[(0.0, ub)] * k,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 200, "ftol": 1e-12})
    w = np.clip(res.x if res.success else np.full(k, 1 / k), 0, None)
    return w / w.sum()


def min_variance(cov: np.ndarray, max_weight: float | None = None, **_) -> np.ndarray:
    scale = np.mean(np.diag(cov))
    return _long_only_opt(lambda w: w @ cov @ w / scale, cov.shape[0], max_weight)


def max_diversification(cov: np.ndarray, max_weight: float | None = None, **_) -> np.ndarray:
    sig = np.sqrt(np.diag(cov))
    return _long_only_opt(lambda w: -(w @ sig) / np.sqrt(w @ cov @ w), cov.shape[0], max_weight)


def hrp(cov: np.ndarray, **_) -> np.ndarray:
    k = cov.shape[0]
    if k <= 2:
        return inverse_vol(cov) if k == 2 else np.ones(1)
    sig = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sig, sig), -1, 1)
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="single"))
    w = np.ones(k)
    clusters = [list(order)]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) < 2:
                continue
            left, right = c[: len(c) // 2], c[len(c) // 2:]
            vl, vr = _cluster_var(cov, left), _cluster_var(cov, right)
            alpha = 1 - vl / (vl + vr)
            w[left] *= alpha
            w[right] *= 1 - alpha
            nxt += [left, right]
        clusters = nxt
    return w / w.sum()


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    sub = cov[np.ix_(idx, idx)]
    iv = 1 / np.diag(sub)
    iv /= iv.sum()
    return float(iv @ sub @ iv)


ALLOCATORS = {
    "equal": equal,
    "inverse_vol": inverse_vol,
    "risk_parity": risk_parity,
    "min_variance": min_variance,
    "max_diversification": max_diversification,
    "hrp": hrp,
}


def allocate(method: str, cov: np.ndarray, budgets: np.ndarray | None = None,
             max_weight: float | None = None) -> np.ndarray:
    try:
        fn = ALLOCATORS[method]
    except KeyError:
        raise ValueError(f"Unknown allocator {method!r}. Available: {sorted(ALLOCATORS)}") from None
    w = fn(cov, budgets=budgets, max_weight=max_weight)
    return cap_weights(w, max_weight)


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Fraction of portfolio variance coming from each asset (sums to 1)."""
    mrc = cov @ w
    return w * mrc / (w @ mrc)
