"""Portfolio construction: turn a strategy's raw target weights into risk-aware sizes.

The strategy decides WHAT to hold (and how much cash to keep); the constructor decides HOW MUCH
of each pick to hold, using a covariance matrix estimated only from returns up to the decision
close. Output keeps the engine's conventions (NaN row = no trade), so the result is still a
causal `generate_weights()` output that serves backtest and live trading alike.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .. import features as F
from ..data.market import MarketData
from .allocators import allocate
from .risk import estimate_cov


@dataclass
class PortfolioConstructor:
    method: str = "risk_parity"     # see allocators.ALLOCATORS
    cov_method: str = "shrink"      # sample | shrink | rmt (correlation cleaning)
    vol_halflife: float = 21.0      # days, EWMA volatility
    corr_lookback: int = 252        # days of returns for correlations
    min_history: int = 63           # picks with fewer return days keep their raw weight
    budgets: str = "signal"         # risk_parity budgets: "signal" (raw weights) | "equal"
    exposure: str = "signal"        # "signal": keep the strategy's gross (its cash calls) | "full"
    target_vol: float | None = None  # annualised; scales gross down when predicted vol is higher
    max_gross: float = 1.0          # long-only, unlevered
    max_weight: float | None = None  # per-asset cap as a fraction of the invested part
    refresh: str | int = "W"        # re-size daily-signal strategies at least this often

    def apply(self, md: MarketData, raw: pd.DataFrame) -> pd.DataFrame:
        raw = raw.reindex(columns=md.symbols)
        rets = md.close.pct_change(fill_method=None).to_numpy()
        due = F.rebalance_mask(raw.index, self.refresh).to_numpy()
        raw_np = raw.to_numpy(dtype=float)
        out = np.full(raw_np.shape, np.nan)
        span = max(self.corr_lookback, int(5 * self.vol_halflife))
        last_in = None
        for i in range(len(raw_np)):
            row = raw_np[i]
            if np.isnan(row).all():
                continue
            row = np.nan_to_num(row, nan=0.0)
            changed = last_in is None or not np.allclose(row, last_in, atol=1e-9)
            last_in = row
            if not (changed or due[i]):
                continue
            out[i] = self._size(row, rets[max(0, i - span + 1): i + 1])
        return pd.DataFrame(out, index=raw.index, columns=raw.columns)

    def _size(self, row: np.ndarray, window: np.ndarray) -> np.ndarray:
        w = np.zeros_like(row)
        picks = np.where(row > 0)[0]
        if len(picks) == 0:
            return w
        gross = min(row.sum(), self.max_gross) if self.exposure == "signal" else self.max_gross
        hist = (~np.isnan(window[:, picks])).sum(axis=0)
        ok, thin = picks[hist >= self.min_history], picks[hist < self.min_history]
        thin_share = row[thin].sum() / row[picks].sum() if len(thin) else 0.0
        w[thin] = row[thin] / row[picks].sum() * gross
        if len(ok):
            cov = estimate_cov(window[:, ok], self.cov_method, self.vol_halflife, self.corr_lookback)
            good = np.isfinite(np.diag(cov)) & (np.diag(cov) > 0)
            if good.all():
                budgets = row[ok] if self.budgets == "signal" else None
                alloc = allocate(self.method, cov, budgets=budgets, max_weight=self.max_weight)
                w[ok] = alloc * (1 - thin_share) * gross
                if self.target_vol:
                    pred = np.sqrt(w[ok] @ cov @ w[ok])
                    if pred > 0:
                        w *= min(1.0, self.target_vol / pred)
            else:  # unusable estimate: keep the raw proportions
                w[ok] = row[ok] / row[picks].sum() * gross
        return w

    def params(self) -> dict:
        return asdict(self)
