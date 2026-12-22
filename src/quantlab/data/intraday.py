"""Intraday bars: build your own history by collecting regularly.

Free intraday data only reaches back a short way (Yahoo: 1-minute bars for about 30 days,
5- to 30-minute bars for 60 days, hourly bars for 730 days). Run `quantlab collect` at least
that often (weekly is plenty for hourly bars) and every run appends the new bars to a local
file, so the history grows beyond what the provider keeps.

Bars are stored with a UTC timestamp index (bar start time), in the instrument's main currency
unit (pounds, not pence), unadjusted for dividends.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from .store import _FMT

log = logging.getLogger(__name__)

# How far back Yahoo serves each interval, in the `period` form yfinance accepts.
YAHOO_MAX_PERIOD = {"1m": "7d", "5m": "60d", "15m": "60d", "30m": "60d", "1h": "730d"}
INTERVAL_DELTA = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h"}
COLUMNS = ["open", "high", "low", "close", "volume"]


def fetch_yahoo_intraday(symbol: str, interval: str = "1h", period: str | None = None) -> pd.DataFrame:
    """Download the intraday bars Yahoo still holds for one symbol."""
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    raw = ticker.history(period=period or YAHOO_MAX_PERIOD[interval], interval=interval,
                         auto_adjust=False, actions=False, prepost=False)
    if raw is None or raw.empty:
        raise ValueError(f"Yahoo returned no {interval} bars for {symbol}")
    df = raw.rename(columns=str.lower)[COLUMNS].astype(float)
    meta = getattr(ticker, "history_metadata", None) or {}
    if meta.get("currency") in ("GBp", "GBX"):
        df[["open", "high", "low", "close"]] /= 100.0
    return df


def standardise_intraday(df: pd.DataFrame, interval: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """UTC index, sorted, no duplicates, no bar that has not finished yet."""
    df = df.copy()
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx.tz_localize(None)
    df.index.name = "time_utc"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    now = (now or pd.Timestamp.now(tz="UTC")).tz_convert("UTC").tz_localize(None)
    finished = df.index + pd.Timedelta(INTERVAL_DELTA[interval]) <= now
    df = df[finished & (df["close"] > 0)]
    return df[COLUMNS]


class IntradayStore:
    def __init__(self, root: Path | str, interval: str = "1h", source: str = "yahoo"):
        if interval not in INTERVAL_DELTA:
            raise ValueError(f"interval must be one of {sorted(INTERVAL_DELTA)}")
        self.interval = interval
        self.root = Path(root) / f"{source}_{interval}"
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, symbol: str) -> Path:
        safe = symbol.replace("^", "IDX_").replace("=", "_").replace("/", "_")
        return self.root / f"{safe}.{_FMT}"

    def load(self, symbol: str) -> pd.DataFrame:
        path = self._path(symbol)
        if not path.exists():
            return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], name="time_utc"))
        if _FMT == "parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, index_col="time_utc", parse_dates=["time_utc"])

    def append(self, symbol: str, bars: pd.DataFrame) -> tuple[int, pd.DataFrame]:
        """Merge new bars into the file. Newer downloads win on overlapping timestamps."""
        old = self.load(symbol)
        merged = pd.concat([old, bars]) if len(old) else bars
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        added = len(merged) - len(old)
        if _FMT == "parquet":
            merged.to_parquet(self._path(symbol))
        else:
            merged.to_csv(self._path(symbol))
        return added, merged


def collect_intraday(symbols: list[str], data_dir: Path | str, interval: str = "1h",
                     fetch: Callable[[str, str], pd.DataFrame] | None = None,
                     pause: float = 1.0, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Fetch recent bars for each symbol and append them. Returns one report row per symbol."""
    fetch = fetch or (lambda sym, iv: fetch_yahoo_intraday(sym, iv))
    store = IntradayStore(data_dir, interval)
    rows = []
    for sym in symbols:
        try:
            bars = standardise_intraday(fetch(sym, interval), interval, now)
            added, merged = store.append(sym, bars)
            rows.append({"symbol": sym, "new_bars": added, "total_bars": len(merged),
                         "first": merged.index.min(), "last": merged.index.max(), "error": ""})
        except Exception as exc:  # one bad symbol must not stop the run
            log.warning("%s: %s", sym, exc)
            rows.append({"symbol": sym, "new_bars": 0, "total_bars": len(store.load(sym)),
                         "first": None, "last": None, "error": str(exc)[:80]})
        if pause:
            time.sleep(pause)
    return pd.DataFrame(rows)


def load_intraday(symbol: str, data_dir: Path | str, interval: str = "1h",
                  tz: str | None = None) -> pd.DataFrame:
    """Read collected bars; pass tz (e.g. "Europe/London") to view them in exchange time."""
    df = IntradayStore(data_dir, interval).load(symbol)
    if tz and len(df):
        df.index = df.index.tz_localize("UTC").tz_convert(tz)
    return df
