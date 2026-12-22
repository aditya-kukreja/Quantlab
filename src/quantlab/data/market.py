"""MarketData: aligned date x symbol panels that strategies and the engine consume."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .instruments import InstrumentBook


@dataclass
class MarketData:
    """Adjusted OHLCV panels (rows = trading days, columns = symbols).

    open/high/low/close are all split- and dividend-adjusted with the same factor,
    so returns computed from any of them include dividends.
    """

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    raw_close: pd.DataFrame
    instruments: InstrumentBook = field(default_factory=InstrumentBook)
    extra: dict[str, pd.DataFrame | pd.Series] = field(default_factory=dict)  # macro, signals

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    def signal_close(self, limit: int = 5) -> pd.DataFrame:
        """Adjusted close with short gaps forward-filled, for computing signals.

        In a mixed US/UK universe each market is closed on the other's holidays, so its
        column is NaN on those dates. Without filling, any rolling or shifted signal touching
        such a date turns NaN and the asset silently drops out of rankings. Filling up to
        `limit` days uses only past prices, so it stays causal; the engine still refuses to
        trade an asset on a day it has no price.
        """
        filled = self.close.ffill(limit=limit)
        return filled.where(self.close.ffill().notna())

    def returns(self, periods: int = 1) -> pd.DataFrame:
        return self.close.pct_change(periods, fill_method=None)

    def slice(self, start=None, end=None) -> "MarketData":
        cut = lambda df: df.loc[start:end]  # noqa: E731
        return MarketData(cut(self.open), cut(self.high), cut(self.low), cut(self.close),
                          cut(self.volume), cut(self.raw_close), self.instruments,
                          {k: (v.loc[start:end] if hasattr(v, "loc") else v) for k, v in self.extra.items()})

    def select(self, symbols: list[str]) -> "MarketData":
        pick = lambda df: df[symbols]  # noqa: E731
        return MarketData(pick(self.open), pick(self.high), pick(self.low), pick(self.close),
                          pick(self.volume), pick(self.raw_close), self.instruments, dict(self.extra))

    @classmethod
    def from_frames(cls, frames: dict[str, pd.DataFrame], instruments: InstrumentBook | None = None,
                    calendar: str = "union") -> "MarketData":
        """Build panels from {symbol: standard frame}.

        calendar="union" keeps every date any symbol traded (others are NaN that day,
        so mixed US/UK universes keep each market's holidays). "intersection" keeps
        only dates where every symbol traded.
        """
        if not frames:
            raise ValueError("No data frames given")
        factor = {s: (f["adj_close"] / f["close"]) for s, f in frames.items()}

        def panel(col: str, adjust: bool) -> pd.DataFrame:
            p = pd.DataFrame({s: (f[col] * factor[s] if adjust else f[col]) for s, f in frames.items()})
            return p.sort_index()

        o, h, l = panel("open", True), panel("high", True), panel("low", True)
        c, v, rc = panel("adj_close", False), panel("volume", False), panel("close", False)
        if calendar == "intersection":
            keep = c.dropna().index
            o, h, l, c, v, rc = (x.loc[keep] for x in (o, h, l, c, v, rc))
        return cls(o, h, l, c, v, rc, instruments or InstrumentBook())


def convert_to_base(md: MarketData, fx: dict[str, pd.Series], base: str = "GBP") -> MarketData:
    """Express every price in the account currency.

    fx maps currency -> Series of (base currency per 1 unit), e.g. fx["USD"] = 1 / GBPUSD.
    Useful to see P&L as a GBP investor; signals are usually better computed in local currency.
    """
    def conv(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for s in df.columns:
            cur = md.instruments[s].currency
            if cur != base:
                if cur not in fx:
                    raise KeyError(f"No FX series for {cur} (needed for {s})")
                series = fx[cur].sort_index()
                rate = series.reindex(series.index.union(df.index)).ffill().reindex(df.index)
                out[s] = df[s] * rate
        return out

    out = MarketData(conv(md.open), conv(md.high), conv(md.low), conv(md.close), md.volume.copy(),
                     conv(md.raw_close), md.instruments, dict(md.extra))
    out.extra["base_currency"] = base
    return out
