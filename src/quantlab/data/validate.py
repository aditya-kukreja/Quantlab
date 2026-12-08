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


def clean_bars(df: pd.DataFrame, max_dev: float = 0.20) -> tuple[pd.DataFrame, dict[str, int]]:
    """Repair the bad-tick patterns seen in real Yahoo LSE data. Returns (clean frame, counts).

    1. Runs of zero-volume "phantom" bars that jump away from the bar before by more than
       max_dev and jump back by more than max_dev after (opposite directions) are dropped. On LSE lines these are quotes from another currency line
       (e.g. SGLN.L / EQQQ.L in 2010-11 print ~1.6x, i.e. the GBPUSD rate, for a day).
    2. Non-positive or missing open/high/low are replaced by the close of that day.
    3. high/low are widened to contain open and close (LSE closing-auction prices often sit
       outside the continuous-trading high/low).
    """
    df = df.copy()
    counts = {"phantom_bars": 0, "filled_ohlc": 0, "widened_hl": 0}
    df = df[df["close"] > 0]
    if df.empty:
        return df, counts

    phantom = _phantom_runs(df, max_dev)
    counts["phantom_bars"] = int(phantom.sum())
    df = df[~phantom]

    for col in ["open", "high", "low"]:
        bad = ~(df[col] > 0)  # catches NaN too
        counts["filled_ohlc"] += int(bad.sum())
        df.loc[bad, col] = df.loc[bad, "close"]

    hi = df[["open", "high", "close"]].max(axis=1)
    lo = df[["open", "low", "close"]].min(axis=1)
    counts["widened_hl"] = int(((hi > df["high"]) | (lo < df["low"])).sum())
    df["high"], df["low"] = hi, lo
    return df, counts


def _phantom_runs(df: pd.DataFrame, max_dev: float) -> pd.Series:
    """Flag zero-volume runs that gap away from the surrounding traded path and gap back.

    Thinly traded lines can go weeks with zero volume while the quoted price drifts normally;
    those runs have no jump at their edges and are kept.
    """
    close = df["close"]
    zero = ~(df["volume"].fillna(0) > 0)
    run_id = (zero != zero.shift()).cumsum()
    flags = pd.Series(False, index=df.index)
    n = len(df)
    for _, idx in close[zero].groupby(run_id[zero]).groups.items():
        i0, i1 = df.index.get_loc(idx[0]), df.index.get_loc(idx[-1])
        before = close.iloc[i0 - 1] if i0 > 0 else None
        after = close.iloc[i1 + 1] if i1 + 1 < n else None
        jump_in = close.iloc[i0] / before - 1 if before else None
        jump_out = after / close.iloc[i1] - 1 if after else None
        if jump_in is None and jump_out is None:
            continue
        if jump_in is None or jump_out is None:  # run at the series edge: one big jump suffices
            bad = abs(jump_in if jump_in is not None else jump_out) > max_dev
        else:
            bad = abs(jump_in) > max_dev and abs(jump_out) > max_dev and jump_in * jump_out < 0
        if bad:
            flags.loc[idx] = True
    # Single zero-volume spikes inside a longer zero-volume run (e.g. INRG.L 2010-12-31).
    r_in = close / close.shift(1) - 1
    r_out = close.shift(-1) / close - 1
    spike = zero & (r_in.abs() > max_dev) & (r_out.abs() > max_dev) & (r_in * r_out < 0)
    return flags | spike
