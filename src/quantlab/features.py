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

    freq: "D" every day, "W" first trading day of each week, "M" first of each month,
    "Q" first of each quarter, or an int N for every N business days.

    Rebalance days depend only on dates up to and including the day itself, so the
    calendar is identical in a backtest and in a live run that only has data up to
    today. (A "last trading day of the month" rule cannot be known on that day without
    a holiday calendar, and silently turns every day of an unfinished month into a
    rebalance day in live trading.) The trade itself fills at the next session.
    """
    index = pd.DatetimeIndex(index)
    s = pd.Series(False, index=index)
    if len(index) == 0:
        return s
    if isinstance(freq, int):
        # Anchor to a fixed epoch so the schedule does not depend on where the data starts.
        days = np.busday_count(np.datetime64("2000-01-03"), index.values.astype("datetime64[D]"))
        s[:] = days % freq == 0
        return s
    if freq == "D":
        s[:] = True
        return s
    period = {"W": "W", "M": "M", "Q": "Q"}[freq]
    prev = index.to_series().shift(1)
    prev.iloc[0] = index[0] - pd.offsets.BDay(1)
    s[:] = index.to_period(period) != pd.DatetimeIndex(prev).to_period(period)
    return s


def apply_rebalance(weights: pd.DataFrame, freq: str | int) -> pd.DataFrame:
    """Keep weights only on rebalance days (NaN rows elsewhere = do not trade)."""
    mask = rebalance_mask(weights.index, freq)
    out = weights.copy()
    out.loc[~mask] = np.nan
    return out
