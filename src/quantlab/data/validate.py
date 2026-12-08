"""Data quality checks run on every download before data reaches a backtest."""
from __future__ import annotations

import pandas as pd


def validate_bars(df: pd.DataFrame, symbol: str = "", max_jump: float = 0.40,
                  max_stale_days: int = 5, max_gap_days: int = 7) -> pd.DataFrame:
    """Return one row per issue found: symbol, date, check, detail."""
    issues: list[dict] = []

    def add(date, check, detail):
        issues.append({"symbol": symbol, "date": date, "check": check, "detail": detail})

    if df.empty:
        add(None, "empty", "no rows")
        return pd.DataFrame(issues)

    px = df[["open", "high", "low", "close", "adj_close"]]
    for d in px.index[(px <= 0).any(axis=1)]:
        add(d, "non_positive_price", "price <= 0")
    for d in px.index[px.isna().any(axis=1)]:
        add(d, "missing_price", "NaN in OHLC")

    bad_hl = (df["high"] < df[["open", "close"]].max(axis=1) * 0.999) | \
             (df["low"] > df[["open", "close"]].min(axis=1) * 1.001)
    for d in df.index[bad_hl]:
        add(d, "ohlc_inconsistent", "high/low outside open/close")

    ret = df["adj_close"].pct_change()
    for d, r in ret[ret.abs() > max_jump].items():
        add(d, "large_move", f"{r:+.1%} in one day (split not adjusted? bad tick?)")

    same = df["close"].diff().eq(0)
    run = same.groupby((~same).cumsum()).cumsum()
    for d in run.index[run == max_stale_days]:
        add(d, "stale_price", f"close unchanged for {max_stale_days}+ days")

    gaps = df.index.to_series().diff().dt.days
    for d, g in gaps[gaps > max_gap_days].items():
        add(d, "date_gap", f"{int(g)} calendar days since previous bar")

    return pd.DataFrame(issues, columns=["symbol", "date", "check", "detail"])


def validate_many(frames: dict[str, pd.DataFrame], **kwargs) -> pd.DataFrame:
    reports = [validate_bars(df, sym, **kwargs) for sym, df in frames.items()]
    reports = [r for r in reports if not r.empty]
    if not reports:
        return pd.DataFrame(columns=["symbol", "date", "check", "detail"])
    return pd.concat(reports, ignore_index=True)


def compare_sources(a: pd.DataFrame, b: pd.DataFrame, tol: float = 0.005) -> pd.DataFrame:
    """Days where two sources disagree on the adjusted daily return by more than `tol`."""
    ra, rb = a["adj_close"].pct_change(), b["adj_close"].pct_change()
    both = pd.concat({"a": ra, "b": rb}, axis=1).dropna()
    diff = (both["a"] - both["b"]).abs()
    return both.assign(diff=diff)[diff > tol]
