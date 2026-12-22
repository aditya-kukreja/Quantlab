"""Covariance estimation with correlation cleaning.

Covariance = D C D, estimated in two parts because they behave differently:

  * volatilities D change quickly, so they come from a short exponentially weighted window;
  * correlations C are noisy and need a long window, then cleaning:
      - "sample": raw sample correlation (noisy when assets ~ observations)
      - "shrink": Ledoit-Wolf shrinkage towards the average-correlation matrix
      - "rmt":    random-matrix denoising: eigenvalues inside the Marchenko-Pastur noise band
                  are replaced by their average, keeping only the signal factors

All functions take a returns window (rows = past days only) and are therefore causal when the
caller passes returns up to and including the decision date.
"""
from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def ewma_vol(returns: np.ndarray, halflife: float = 21.0) -> np.ndarray:
    """Annualised exponentially weighted volatility per column (NaNs ignored)."""
    n = returns.shape[0]
    w = 0.5 ** (np.arange(n)[::-1] / halflife)
    out = np.empty(returns.shape[1])
    for j in range(returns.shape[1]):
        r = returns[:, j]
        ok = ~np.isnan(r)
        if ok.sum() < 5:
            out[j] = np.nan
            continue
        ww = w[ok] / w[ok].sum()
        out[j] = np.sqrt(np.sum(ww * r[ok] ** 2) * TRADING_DAYS)  # zero-mean: robust for daily data
    return out


def sample_corr(returns: np.ndarray) -> np.ndarray:
    """Pairwise-complete correlation, repaired to be positive semi-definite."""
    k = returns.shape[1]
    c = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            ok = ~np.isnan(returns[:, i]) & ~np.isnan(returns[:, j])
            if ok.sum() > 10:
                a, b = returns[ok, i], returns[ok, j]
                sa, sb = a.std(), b.std()
                c[i, j] = c[j, i] = 0.0 if sa == 0 or sb == 0 else np.corrcoef(a, b)[0, 1]
    return nearest_corr(c)


def nearest_corr(c: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Clip negative eigenvalues and rescale to unit diagonal."""
    vals, vecs = np.linalg.eigh((c + c.T) / 2)
    vals = np.clip(vals, floor, None)
    c = (vecs * vals) @ vecs.T
    d = np.sqrt(np.diag(c))
    c = c / np.outer(d, d)
    np.fill_diagonal(c, 1.0)
    return c


def shrink_corr(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the correlation matrix towards constant correlation.

    Works on standardised returns, so the target is "every pair has the average correlation".
    Returns (cleaned correlation, shrinkage intensity in [0, 1]).
    """
    x = _standardise(returns)
    t, k = x.shape
    if k < 2 or t < 3:
        return np.eye(k), 1.0
    s = x.T @ x / t
    rbar = (s.sum() - np.trace(s)) / (k * (k - 1))
    target = np.full((k, k), rbar)
    np.fill_diagonal(target, 1.0)
    # pi: sum of asymptotic variances of the sample correlation entries
    x2 = x ** 2
    pi_mat = (x2.T @ x2) / t - s ** 2
    pi = pi_mat.sum()
    gamma = ((s - target) ** 2).sum()
    # rho (Ledoit-Wolf 2003, unit variances): sum_i pi_ii + rbar/2 * sum_{i!=j} (th_ij + th_ji),
    # with th_ij = E[(x_i^2 - 1)(x_i x_j - s_ij)] = E[x_i^3 x_j] - s_ij
    theta = (x ** 3).T @ x / t - s
    rho = np.trace(pi_mat) + rbar * (theta.sum() - np.trace(theta))
    kappa = (pi - rho) / gamma if gamma > 0 else 1.0
    delta = float(np.clip(kappa / t, 0.0, 1.0))
    return nearest_corr(delta * target + (1 - delta) * s), delta


def rmt_corr(returns: np.ndarray) -> tuple[np.ndarray, int]:
    """Marchenko-Pastur eigenvalue clipping. Returns (cleaned correlation, n signal factors)."""
    x = _standardise(returns)
    t, k = x.shape
    if k < 2:
        return np.eye(k), k
    c = nearest_corr(x.T @ x / t)
    vals, vecs = np.linalg.eigh(c)
    q = k / t
    lam_max = (1 + np.sqrt(q)) ** 2
    noise = vals < lam_max
    if noise.all():  # keep at least the market factor
        noise[-1] = False
    if noise.any():
        vals = vals.copy()
        vals[noise] = vals[noise].mean()  # preserves the trace
    return nearest_corr((vecs * vals) @ vecs.T), int((~noise).sum())


def _standardise(returns: np.ndarray) -> np.ndarray:
    """Demean and scale each column to unit variance; missing values become 0 (no information)."""
    x = returns - np.nanmean(returns, axis=0)
    sd = np.nanstd(x, axis=0)
    sd[~(sd > 0)] = 1.0
    x = x / sd
    return np.nan_to_num(x, nan=0.0)


def estimate_cov(returns: np.ndarray, method: str = "shrink", vol_halflife: float = 21.0,
                 corr_lookback: int = 252) -> np.ndarray:
    """Annualised covariance from a returns window (oldest first).

    method: "sample" | "shrink" | "rmt" for the correlation part; volatility is always EWMA.
    """
    vol = ewma_vol(returns, vol_halflife)
    window = returns[-corr_lookback:]
    if method == "sample":
        corr = sample_corr(window)
    elif method == "shrink":
        corr, _ = shrink_corr(window)
    elif method == "rmt":
        corr, _ = rmt_corr(window)
    else:
        raise ValueError(f"Unknown covariance method {method!r}")
    return corr * np.outer(vol, vol)
