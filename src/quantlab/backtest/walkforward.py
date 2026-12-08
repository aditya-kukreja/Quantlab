"""Parameter sweeps and walk-forward optimisation.

Walk-forward: pick parameters on a training window, trade them on the next
unseen window, roll forward, and stitch the unseen windows together. The
stitched curve is the honest estimate of what the *process* of choosing
parameters would have earned.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import Backtester
from .metrics import compute_metrics, sharpe


def param_grid(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def sweep(strategy_cls, md, grid: dict[str, list], backtester: Backtester | None = None,
          start=None, end=None, fixed: dict | None = None) -> pd.DataFrame:
    """Backtest every parameter combination; returns one row of metrics per combination."""
    bt = backtester or Backtester()
    rows = []
    combos = param_grid(grid)
    for params in combos:
        strat = strategy_cls(**{**(fixed or {}), **params})
        res = bt.run(md, strat.generate_weights(md), start, end)
        m = compute_metrics(res.returns, turnover=res.turnover, costs=res.costs, equity=res.equity,
                            weights=res.weights, n_trials=len(combos))
        rows.append({**params, **{k: m.get(k) for k in
                                  ["cagr", "volatility", "sharpe", "max_drawdown", "annual_turnover",
                                   "annual_cost_drag", "avg_holding_days", "deflated_sharpe"]}})
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False, ignore_index=True)


@dataclass
class WalkForwardResult:
    returns: pd.Series            # stitched out-of-sample daily returns
    folds: pd.DataFrame           # per fold: windows, chosen params, in/out-of-sample Sharpe
    n_trials: int

    def metrics(self, benchmark=None) -> dict:
        return compute_metrics(self.returns, benchmark=benchmark, n_trials=self.n_trials)


def walk_forward(strategy_cls, md, grid: dict[str, list], backtester: Backtester | None = None,
                 train_years: float = 5, test_years: float = 1, anchored: bool = False,
                 objective=sharpe, fixed: dict | None = None, start=None) -> WalkForwardResult:
    bt = backtester or Backtester()
    combos = param_grid(grid)
    # Strategies are causal, so weights can be computed once on the full history.
    weights = {i: strategy_cls(**{**(fixed or {}), **p}).generate_weights(md) for i, p in enumerate(combos)}

    dates = md.dates if start is None else md.dates[md.dates >= pd.Timestamp(start)]
    first = dates[0]
    fold_start = first + pd.DateOffset(years=train_years)
    oos, rows = [], []
    while fold_start < dates[-1]:
        fold_end = min(fold_start + pd.DateOffset(years=test_years), dates[-1] + pd.Timedelta(days=1))
        train_lo = first if anchored else fold_start - pd.DateOffset(years=train_years)
        train_hi = fold_start - pd.Timedelta(days=1)
        scores = []
        for i in range(len(combos)):
            r = bt.run(md, weights[i], train_lo, train_hi).returns
            scores.append(objective(r))
        scores = np.array(scores, dtype=float)
        best = int(np.nanargmax(scores)) if np.isfinite(scores).any() else 0
        test = bt.run(md, weights[best], fold_start, fold_end - pd.Timedelta(days=1)).returns
        oos.append(test)
        rows.append({"train_start": train_lo.date(), "train_end": train_hi.date(),
                     "test_start": fold_start.date(), "test_end": (fold_end - pd.Timedelta(days=1)).date(),
                     **{f"p_{k}": v for k, v in combos[best].items()},
                     "is_sharpe": scores[best], "oos_sharpe": sharpe(test)})
        fold_start = fold_end
    returns = pd.concat(oos).sort_index() if oos else pd.Series(dtype=float)
    returns = returns[~returns.index.duplicated()]
    return WalkForwardResult(returns, pd.DataFrame(rows), n_trials=len(combos))
