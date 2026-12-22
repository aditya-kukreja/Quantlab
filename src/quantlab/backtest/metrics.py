"""Performance and robustness statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649


def drawdown(equity_or_returns: pd.Series, is_returns: bool = False) -> pd.Series:
    eq = (1 + equity_or_returns).cumprod() if is_returns else equity_or_returns
    return eq / eq.cummax() - 1


def sharpe(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    r = returns.dropna()
    sd = r.std()
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else np.nan


def probabilistic_sharpe(returns: pd.Series, sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > sr_benchmark) given sample length, skew and kurtosis (Bailey & Lopez de Prado).

    Sharpe ratios here are per period (daily), not annualised.
    """
    r = returns.dropna()
    t = len(r)
    if t < 30 or r.std() == 0:
        return np.nan
    sr = r.mean() / r.std()
    skew, kurt = stats.skew(r), stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(t - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected best per-period Sharpe among n_trials strategies with zero true skill."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(returns: pd.Series, n_trials: int, sr_variance: float | None = None) -> float:
    """Probability the Sharpe is real after accounting for how many variants you tried.

    sr_variance: variance of per-period Sharpe ratios across the trials you ran. If unknown,
    the variance of the Sharpe estimator under no skill, 1/(T-1), is used.
    """
    r = returns.dropna()
    if sr_variance is None:
        sr_variance = 1 / max(len(r) - 1, 1)
    return probabilistic_sharpe(r, expected_max_sharpe(n_trials, sr_variance))


def compute_metrics(returns: pd.Series, benchmark: pd.Series | None = None,
                    turnover: pd.Series | None = None, costs: pd.Series | None = None,
                    equity: pd.Series | None = None, weights: pd.DataFrame | None = None,
                    trades: pd.DataFrame | None = None, n_trials: int = 1,
                    periods: int = TRADING_DAYS) -> dict:
    r = returns.dropna()
    if len(r) < 2:
        return {}
    eq = (1 + r).cumprod()
    years = len(r) / periods
    total = eq.iloc[-1] - 1
    cagr = eq.iloc[-1] ** (1 / years) - 1 if years > 0 and eq.iloc[-1] > 0 else np.nan
    vol = r.std() * np.sqrt(periods)
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(periods)  # downside deviation
    dd = drawdown(eq)
    mdd = dd.min()
    under = dd < 0
    dd_len = under.groupby((~under).cumsum()).cumsum().max() if under.any() else 0

    m: dict = {
        "start": r.index[0].date(), "end": r.index[-1].date(), "years": years,
        "total_return": total, "cagr": cagr, "volatility": vol,
        "sharpe": sharpe(r, periods),
        "sortino": (r.mean() * periods / downside) if downside > 0 else np.nan,
        "max_drawdown": mdd,
        "max_drawdown_days": int(dd_len),
        "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "best_day": r.max(), "worst_day": r.min(),
        "pct_positive_days": (r > 0).mean(),
        "skew": float(stats.skew(r)), "kurtosis": float(stats.kurtosis(r)),
        "psr": probabilistic_sharpe(r),
        "n_trials": n_trials,
        "deflated_sharpe": deflated_sharpe(r, n_trials),
    }
    monthly = (1 + r).resample("ME").prod() - 1
    m["pct_positive_months"] = (monthly > 0).mean()
    m["worst_month"] = monthly.min()

    if turnover is not None:
        m["annual_turnover"] = turnover.reindex(r.index).fillna(0).mean() * periods
    if costs is not None and equity is not None:
        m["annual_cost_drag"] = (costs / equity.shift().bfill()).reindex(r.index).fillna(0).mean() * periods
    if weights is not None:
        gross = weights.abs().sum(axis=1).reindex(r.index)
        m["avg_exposure"] = gross.mean()
        if turnover is not None:
            daily_turn = turnover.reindex(r.index).fillna(0).mean()
            m["avg_holding_days"] = (gross.mean() / daily_turn * 2) if daily_turn > 0 else np.nan
        m["avg_positions"] = (weights.abs() > 1e-4).sum(axis=1).reindex(r.index).mean()
    if trades is not None:
        m["n_trades"] = len(trades)

    if benchmark is not None:
        b = benchmark.reindex(r.index).fillna(0)
        cov = np.cov(r, b)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else np.nan
        active = r - b
        beq = (1 + b).cumprod()
        m.update({
            "bench_cagr": beq.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
            "bench_sharpe": sharpe(b, periods),
            "bench_max_drawdown": drawdown(beq).min(),
            "beta": beta,
            "alpha_annual": (r.mean() - beta * b.mean()) * periods if np.isfinite(beta) else np.nan,
            "correlation": r.corr(b),
            "information_ratio": sharpe(active, periods),
        })
    return m


_PCT = {"total_return", "cagr", "volatility", "max_drawdown", "best_day", "worst_day",
        "pct_positive_days", "pct_positive_months", "worst_month", "annual_cost_drag",
        "avg_exposure", "bench_cagr", "bench_max_drawdown", "alpha_annual", "psr", "deflated_sharpe"}


def format_metrics(m: dict) -> pd.Series:
    out = {}
    for k, v in m.items():
        if isinstance(v, (float, np.floating)):
            out[k] = "n/a" if not np.isfinite(v) else (f"{v:.1%}" if k in _PCT else f"{v:.2f}")
        else:
            out[k] = v
    return pd.Series(out, dtype=object)
