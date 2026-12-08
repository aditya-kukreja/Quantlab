"""Quick signal research before a full backtest.

Ask "does this signal predict returns over my holding period at all?" first.
If the information coefficient (IC) is near zero at 2-20 day horizons, no
amount of portfolio engineering will rescue it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.market import MarketData


def forward_returns(md: MarketData, horizons=(1, 2, 5, 10, 20)) -> dict[int, pd.DataFrame]:
    """Return from the next open (when you could actually trade) to the open h days later."""
    o = md.open
    entry = o.shift(-1)
    return {h: o.shift(-1 - h) / entry - 1 for h in horizons}


def information_coefficient(signal: pd.DataFrame, fwd: pd.DataFrame, min_assets: int = 5) -> pd.Series:
    """Daily cross-sectional Spearman rank correlation between signal and forward return."""
    s = signal.rank(axis=1)
    f = fwd.reindex_like(signal).rank(axis=1)
    valid = s.notna() & f.notna()
    s, f = s.where(valid), f.where(valid)
    n = valid.sum(axis=1)
    sc = s.sub(s.mean(axis=1), axis=0)
    fc = f.sub(f.mean(axis=1), axis=0)
    ic = (sc * fc).sum(axis=1) / np.sqrt((sc**2).sum(axis=1) * (fc**2).sum(axis=1))
    return ic.where(n >= min_assets).dropna()


def ic_summary(signal: pd.DataFrame, md: MarketData, horizons=(1, 2, 5, 10, 20),
               min_assets: int = 5) -> pd.DataFrame:
    """Mean IC, its t-stat and hit rate per horizon. |t| > 3 is worth a closer look.

    IC values on overlapping horizons are autocorrelated, so the t-stat uses
    non-overlapping samples (every h-th day).
    """
    rows = []
    for h, fwd in forward_returns(md, horizons).items():
        ic = information_coefficient(signal, fwd, min_assets)
        sample = ic.iloc[::h]
        t = sample.mean() / sample.std() * np.sqrt(len(sample)) if len(sample) > 2 else np.nan
        rows.append({"horizon_days": h, "mean_ic": ic.mean(), "ic_std": ic.std(),
                     "ic_ir": ic.mean() / ic.std() if ic.std() > 0 else np.nan,
                     "t_stat": t, "pct_positive": (ic > 0).mean(), "n_days": len(ic)})
    return pd.DataFrame(rows).set_index("horizon_days")


def quantile_returns(signal: pd.DataFrame, fwd: pd.DataFrame, q: int = 5) -> pd.Series:
    """Average forward return of each signal quantile (1 = lowest signal). Look for a monotonic line."""
    def bucket(row):
        valid = row.dropna()
        if len(valid) < q:
            return pd.Series(np.nan, index=row.index)
        return pd.qcut(valid.rank(method="first"), q, labels=False).reindex(row.index) + 1

    buckets = signal.apply(bucket, axis=1)
    stacked = pd.DataFrame({"q": buckets.stack(), "fwd": fwd.reindex_like(signal).stack()}).dropna()
    return stacked.groupby("q")["fwd"].mean()


def event_study(events: pd.DataFrame, md: MarketData, horizon: int = 20) -> pd.DataFrame:
    """Average cumulative return path after an event (True cells), entering at the next open,
    compared with the average path on all days. Good for time-series signals like RSI(2) < 10.
    """
    o = md.open
    paths, base = [], []
    for h in range(1, horizon + 1):
        fwd = o.shift(-1 - h) / o.shift(-1) - 1
        paths.append(fwd.where(events).stack().mean())
        base.append(fwd.stack().mean())
    n_events = int(events.sum().sum())
    return pd.DataFrame({"after_event": paths, "all_days": base, "edge": np.subtract(paths, base)},
                        index=pd.RangeIndex(1, horizon + 1, name="days_held")).assign(n_events=n_events)
