"""Local price cache. Each symbol is downloaded once, then topped up incrementally."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .providers import Provider

log = logging.getLogger(__name__)

try:  # parquet is faster and smaller; CSV is the fallback when pyarrow is missing
    import pyarrow  # noqa: F401
    _FMT = "parquet"
except ImportError:  # pragma: no cover - depends on environment
    _FMT = "csv"


class DataStore:
    def __init__(self, root: Path | str, provider: Provider):
        self.provider = provider
        self.root = Path(root) / provider.name
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, symbol: str) -> Path:
        safe = symbol.replace("^", "IDX_").replace("=", "_").replace("/", "_")
        return self.root / f"{safe}.{_FMT}"

    def load_cached(self, symbol: str) -> pd.DataFrame | None:
        path = self._path(symbol)
        if not path.exists():
            return None
        if _FMT == "parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path, index_col="date", parse_dates=["date"])

    def save(self, symbol: str, df: pd.DataFrame) -> None:
        path = self._path(symbol)
        if _FMT == "parquet":
            df.to_parquet(path)
        else:
            df.to_csv(path)

    def get(self, symbol: str, start: str | None = None, end: str | None = None,
            refresh: bool = False) -> pd.DataFrame:
        cached = None if refresh else self.load_cached(symbol)
        today = pd.Timestamp.today().normalize()
        if cached is not None and not cached.empty:
            last = cached.index.max()
            need_start = start is not None and pd.Timestamp(start) < cached.index.min() - pd.Timedelta(days=7)
            # Any calendar day after the last bar may hold a new close (providers drop bars for
            # sessions still in progress), so top up whenever the cache ends before today.
            stale = last < today and (end is None or pd.Timestamp(end) > last)
            if need_start:
                fresh = self.provider.fetch(symbol, start=start, end=end)
                df = fresh.combine_first(cached)
                self.save(symbol, df)
            elif stale:
                try:
                    # Re-fetch a few overlapping days: a split or dividend changes past adj_close.
                    fresh = self.provider.fetch(symbol, start=str((last - pd.Timedelta(days=10)).date()), end=end)
                    if _adjustment_changed(cached, fresh):
                        log.info("%s: adjustment changed, re-downloading full history", symbol)
                        fresh = self.provider.fetch(symbol, start=start, end=end)
                        df = fresh
                    else:
                        df = pd.concat([cached[cached.index < fresh.index.min()], fresh])
                    self.save(symbol, df)
                except Exception as exc:  # keep working from cache if the source is down
                    log.warning("%s: top-up failed (%s); using cached data", symbol, exc)
                    df = cached
            else:
                df = cached
        else:
            df = self.provider.fetch(symbol, start=start, end=end)
            self.save(symbol, df)
        return df.loc[start:end] if (start or end) else df

    def get_many(self, symbols: list[str], start: str | None = None, end: str | None = None,
                 refresh: bool = False, skip_errors: bool = True) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                out[sym] = self.get(sym, start, end, refresh)
            except Exception as exc:
                if not skip_errors:
                    raise
                log.warning("Skipping %s: %s", sym, exc)
        return out


def _adjustment_changed(cached: pd.DataFrame, fresh: pd.DataFrame, tol: float = 1e-4) -> bool:
    common = cached.index.intersection(fresh.index)
    if len(common) == 0:
        return False
    a = cached.loc[common, "adj_close"] / cached.loc[common, "close"]
    b = fresh.loc[common, "adj_close"] / fresh.loc[common, "close"]
    return bool(((a - b).abs() > tol).any())
