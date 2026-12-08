"""Building blocks for signals. Everything here is causal: the value on date t
uses data up to and including the close of t, never later."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.rolling(n, min_periods=n).mean()


def ema(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.ewm(span=n, adjust=False, min_periods=n).mean()


def momentum(close: pd.DataFrame, lookback: int, skip: int = 0) -> pd.DataFrame:
    """Return from t-lookback to t-skip (skip>0 avoids the short-term reversal effect)."""
    return close.shift(skip) / close.shift(lookback) - 1


def realized_vol(close: pd.DataFrame, n: int = 63, annualise: bool = True) -> pd.DataFrame:
    vol = close.pct_change(fill_method=None).rolling(n, min_periods=max(5, n // 2)).std()
    return vol * np.sqrt(252) if annualise else vol


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder's RSI."""
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / down.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(down != 0, 100.0).where(up.notna())


def atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    prev = close.shift()
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()]).groupby(level=0).max()
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def zscore(df: pd.DataFrame, n: int) -> pd.DataFrame:
    m = df.rolling(n, min_periods=n).mean()
    s = df.rolling(n, min_periods=n).std()
    return (df - m) / s


def cs_rank(df: pd.DataFrame, pct: bool = True) -> pd.DataFrame:
    """Cross-sectional rank across symbols on each date (1 = highest)."""
    return df.rank(axis=1, ascending=False, pct=pct)


def cs_zscore(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)


def rebalance_mask(index: pd.DatetimeIndex, freq: str | int = "W") -> pd.Series:
    """True on rebalance days.

    freq: "D" daily, "W" last trading day of each week, "M" last of each month,
    "Q" last of each quarter, or an int N for every N trading days.
    """
    s = pd.Series(False, index=index)
    if isinstance(freq, int):
        s.iloc[::freq] = True
        return s
    if freq == "D":
        s[:] = True
        return s
    period = {"W": "W", "M": "M", "Q": "Q"}[freq]
    last = index.to_series().groupby(index.to_period(period)).max()
    s.loc[last.values] = True
    return s


def apply_rebalance(weights: pd.DataFrame, freq: str | int) -> pd.DataFrame:
    """Keep weights only on rebalance days (NaN rows elsewhere = do not trade)."""
    mask = rebalance_mask(weights.index, freq)
    out = weights.copy()
    out.loc[~mask] = np.nan
    return out
