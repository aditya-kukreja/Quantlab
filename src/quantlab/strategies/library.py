"""Example strategies. They are starting hypotheses to test, not recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import features as F
from ..data.market import MarketData
from .base import Strategy


class BuyAndHold(Strategy):
    name = "buy_and_hold"
    description = "Equal weight across the universe (or chosen symbols), rebalanced periodically."
    default_params = {"symbols": None, "rebalance": "M"}

    def generate_weights(self, md: MarketData) -> pd.DataFrame:
        syms = self.symbols or md.symbols
        avail = md.signal_close()[syms].notna()
        w = avail.div(avail.sum(axis=1), axis=0).fillna(0.0)
        w = w.reindex(columns=md.symbols, fill_value=0.0)
        return F.apply_rebalance(w, self.rebalance)


class CrossSectionalMomentum(Strategy):
    """Hypothesis: assets that outperformed over the past few months keep outperforming
    over the next few weeks (Jegadeesh & Titman; Moskowitz et al. for asset classes)."""

    name = "xs_momentum"
    description = "Hold the top N assets by past return, rebalanced weekly or monthly."
    default_params = {
        "lookback": 126,        # trading days of past return to rank on
        "skip": 5,              # ignore the most recent days (short-term reversal)
        "top_n": 3,
        "rebalance": "W",
        "weighting": "inverse_vol",  # equal | inverse_vol
        "vol_lookback": 63,
        "absolute_filter": True,     # only hold assets whose own momentum is positive
        "trend_sma": 0,              # >0: also require close above this SMA
    }

    def generate_weights(self, md: MarketData) -> pd.DataFrame:
        close = md.signal_close()
        mom = F.momentum(close, self.lookback, self.skip)
        rank = mom.rank(axis=1, ascending=False)
        pick = rank <= self.top_n
        if self.absolute_filter:
            pick &= mom > 0
        if self.trend_sma:
            pick &= close > F.sma(close, self.trend_sma)
        if self.weighting == "inverse_vol":
            iv = 1 / F.realized_vol(close, self.vol_lookback)
            raw = iv.where(pick)
            w = raw.div(raw.sum(axis=1), axis=0) * (pick.sum(axis=1) / self.top_n).values[:, None]
        else:
            w = pick.astype(float) / self.top_n
        w = w.fillna(0.0).where(mom.notna().any(axis=1), np.nan, axis=0)
        return F.apply_rebalance(w, self.rebalance)


class RSI2MeanReversion(Strategy):
    """Hypothesis: in an uptrend, sharp 1-3 day pullbacks in liquid ETFs tend to bounce
    within days (Connors RSI(2) style). Holding period: 2 to ~10 days."""

    name = "rsi2_reversion"
    description = "Buy oversold dips above the 200-day average; exit on a bounce or after max_hold days."
    default_params = {
        "rsi_period": 2,
        "entry": 10.0,          # buy when RSI below this
        "exit_sma": 5,          # sell when close rises above this SMA
        "trend_sma": 200,       # only buy above this SMA
        "max_hold": 10,         # trading days
        "max_positions": 4,
    }

    def generate_weights(self, md: MarketData) -> pd.DataFrame:
        close = md.signal_close()
        r = F.rsi(close, self.rsi_period).to_numpy()
        up = (close > F.sma(close, self.trend_sma)).to_numpy()
        exit_line = F.sma(close, self.exit_sma).to_numpy()
        c = close.to_numpy()
        n, k = c.shape
        held = np.zeros(k, dtype=bool)
        age = np.zeros(k, dtype=int)
        out = np.zeros((n, k))
        for i in range(n):
            # exits first
            age[held] += 1
            exits = held & ((c[i] > exit_line[i]) | (age >= self.max_hold) | np.isnan(c[i]))
            held &= ~exits
            age[~held] = 0
            # entries, most oversold first, up to the position limit
            slots = self.max_positions - held.sum()
            if slots > 0:
                cand = np.where(~held & (r[i] < self.entry) & up[i] & ~np.isnan(r[i]))[0]
                if len(cand):
                    cand = cand[np.argsort(r[i][cand])][:slots]
                    held[cand] = True
                    age[cand] = 0
            out[i] = held / self.max_positions
        return pd.DataFrame(out, index=close.index, columns=close.columns)


class TrendVolTarget(Strategy):
    """Hypothesis: time-series trend (price above its long average) persists, and scaling
    each position to equal risk gives a smoother ride than equal capital."""

    name = "trend_vol_target"
    description = "Long assets in an uptrend, sized by inverse volatility to a portfolio vol target."
    default_params = {
        "fast": 50,
        "slow": 200,
        "target_vol": 0.10,     # annualised portfolio volatility target
        "vol_lookback": 63,
        "max_weight": 0.35,
        "rebalance": "W",
    }

    def generate_weights(self, md: MarketData) -> pd.DataFrame:
        close = md.signal_close()
        on = F.sma(close, self.fast) > F.sma(close, self.slow)
        vol = F.realized_vol(close, self.vol_lookback)
        n_on = on.sum(axis=1).replace(0, np.nan)
        # Equal risk per active asset; ignoring correlation makes this conservative.
        raw = (self.target_vol / vol).where(on).div(np.sqrt(n_on), axis=0)
        w = raw.clip(upper=self.max_weight)
        gross = w.sum(axis=1)
        w = w.div(gross.clip(lower=1.0), axis=0).fillna(0.0)
        w = w.where(F.sma(close, self.slow).notna().any(axis=1), np.nan, axis=0)
        return F.apply_rebalance(w, self.rebalance)


class ShortTermReversal(Strategy):
    """Hypothesis: within a group of similar assets, last week's losers beat last week's
    winners over the following week (liquidity-provision effect)."""

    name = "st_reversal"
    description = "Hold the bottom N assets by past-week return, rebalanced weekly."
    default_params = {"lookback": 5, "bottom_n": 3, "rebalance": "W", "trend_sma": 200}

    def generate_weights(self, md: MarketData) -> pd.DataFrame:
        close = md.signal_close()
        ret = F.momentum(close, self.lookback)
        eligible = close > F.sma(close, self.trend_sma) if self.trend_sma else close.notna()
        rank = ret.where(eligible).rank(axis=1, ascending=True)
        w = (rank <= self.bottom_n).astype(float) / self.bottom_n
        w = w.where(ret.notna().any(axis=1), np.nan, axis=0)
        return F.apply_rebalance(w, self.rebalance)
