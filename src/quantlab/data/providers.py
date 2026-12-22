"""Data providers. Each returns one standard daily frame per symbol:

    index: tz-naive DatetimeIndex named "date" (one row per trading day)
    columns: open, high, low, close, adj_close, volume

`close` is the raw traded close; `adj_close` is split- and dividend-adjusted.
All prices are in the instrument's main currency unit (pounds, not pence).
"""
from __future__ import annotations

import io
import logging
import time
import zlib
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import requests

from .validate import clean_bars

log = logging.getLogger(__name__)

STANDARD_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if "adj_close" not in df:
        df["adj_close"] = df["close"]
    if "volume" not in df:
        df["volume"] = np.nan
    return df[STANDARD_COLUMNS].astype(float)


def dividend_adjusted_close(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """Back-adjust a (split-adjusted) close for cash dividends, CRSP/Yahoo style.

    For each ex-date d, every close before d is multiplied by (1 - D_d / C_{d-1}).
    `dividends` must be in the same unit as `close` and indexed by ex-date; a dividend dated on
    a non-trading day is applied on the next bar.
    """
    divs = dividends[dividends > 0]
    if divs.empty or close.empty:
        return close.copy()
    pos = close.index.searchsorted(divs.index)  # next bar on or after each ex-date
    ok = (pos > 0) & (pos < len(close))
    acc = np.zeros(len(close))  # plain array: pandas >= 3 hands out read-only .values views
    np.add.at(acc, pos[ok], divs.to_numpy(dtype=float)[ok])
    per_bar = pd.Series(acc, index=close.index)
    prev_close = close.shift(1)
    ratio = (1 - per_bar / prev_close).where(per_bar > 0, 1.0).clip(lower=0.5)  # guard bad data
    # factor at t = product of ratios on bars strictly after t
    factor = ratio[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return close * factor


class Provider(ABC):
    name: str = "base"

    @abstractmethod
    def fetch(self, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        """Download daily bars for one symbol."""


class YahooProvider(Provider):
    """Yahoo Finance via the unofficial `yfinance` package.

    Broadest free coverage (LSE, Europe, ETFs, indices, FX, crypto, futures) but
    no SLA and IP rate limits, so calls are throttled and results always cached.
    """

    name = "yahoo"

    def __init__(self, pause: float = 1.0):
        self.pause = pause

    def fetch(self, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install yfinance") from exc
        ticker = yf.Ticker(symbol)
        raw = ticker.history(start=start or "1990-01-01", end=end, auto_adjust=False, actions=True)
        time.sleep(self.pause)
        if raw is None or raw.empty:
            raise ValueError(f"Yahoo returned no data for {symbol}")
        meta = getattr(ticker, "history_metadata", None) or {}
        df = raw.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                                 "Volume": "volume"})
        divs = df["Dividends"] if "Dividends" in df else pd.Series(dtype=float)
        df = df[["open", "high", "low", "close", "volume"]]
        df = _drop_unfinished_bar(df, meta)
        if meta.get("currency") in ("GBp", "GBX"):  # LSE quotes in pence -> convert to pounds
            df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]] / 100.0
            divs = divs / 100.0  # Yahoo gives dividends in the same unit as the price
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        divs.index = pd.to_datetime(divs.index).tz_localize(None).normalize()
        df, counts = clean_bars(df)
        if any(counts.values()):
            log.info("%s: cleaned %s", symbol, counts)
        # Yahoo's own "Adj Close" under-applies dividends ~100x on GBp lines (it mixes pence and
        # pounds), so build the dividend adjustment ourselves from the raw close and dividends.
        df["adj_close"] = dividend_adjusted_close(df["close"], divs)
        return _standardise(df)


def _drop_unfinished_bar(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Yahoo returns today's bar while the session is still open; it is not a close yet."""
    try:
        end = meta["currentTradingPeriod"]["regular"]["end"]
        tz = meta["exchangeTimezoneName"]
    except (KeyError, TypeError):
        return df
    session_end = pd.Timestamp(end, unit="s") if isinstance(end, (int, float)) else pd.Timestamp(end)
    session_end = session_end.tz_localize("UTC") if session_end.tzinfo is None else session_end
    now = pd.Timestamp.now(tz="UTC")
    last = pd.Timestamp(df.index[-1])
    last = last.tz_convert(tz) if last.tzinfo else last.tz_localize(tz)
    if now < session_end + pd.Timedelta(minutes=20) and last.date() == session_end.tz_convert(tz).date():
        return df.iloc[:-1]
    return df


class TiingoProvider(Provider):
    """Tiingo end-of-day prices (free Starter: 50 req/hour, 1,000/day, 500 symbols/month)."""

    name = "tiingo"
    URL = "https://api.tiingo.com/tiingo/daily/{symbol}/prices"

    def __init__(self, api_key: str | None, pause: float = 0.5):
        if not api_key:
            raise ValueError("Set TIINGO_API_KEY in .env (free key from tiingo.com)")
        self.api_key = api_key
        self.pause = pause

    def fetch(self, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        params = {"startDate": start or "1990-01-01", "format": "json"}
        if end:
            params["endDate"] = end
        headers = {"Authorization": f"Token {self.api_key}", "Content-Type": "application/json"}
        r = requests.get(self.URL.format(symbol=symbol.replace(".", "-")), params=params,
                         headers=headers, timeout=30)
        time.sleep(self.pause)
        r.raise_for_status()
        rows = r.json()
        if not rows:
            raise ValueError(f"Tiingo returned no data for {symbol}")
        df = pd.DataFrame(rows).set_index("date")
        # Use Tiingo's adjusted OHLC ratio to build adj_close, keep raw close as traded price.
        df = df.rename(columns={"adjClose": "adj_close"})
        if df["close"].isna().all():
            raise ValueError(f"Tiingo returned no prices for {symbol}")
        return _standardise(df[["open", "high", "low", "close", "adj_close", "volume"]])


class StooqProvider(Provider):
    """Stooq CSV downloads. Since early 2026 Stooq requires a free API key from its site.

    Symbols use Stooq format: aapl.us, vod.uk, ^spx, eurusd. If Stooq renames
    its key parameter, change KEY_PARAM below.
    """

    name = "stooq"
    URL = "https://stooq.com/q/d/l/"
    KEY_PARAM = "apikey"

    def __init__(self, api_key: str | None = None, pause: float = 1.0):
        self.api_key = api_key
        self.pause = pause

    def fetch(self, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        params = {"s": symbol.lower(), "i": "d"}
        if start:
            params["d1"] = pd.Timestamp(start).strftime("%Y%m%d")
        if end:
            params["d2"] = pd.Timestamp(end).strftime("%Y%m%d")
        if self.api_key:
            params[self.KEY_PARAM] = self.api_key
        r = requests.get(self.URL, params=params, timeout=30)
        time.sleep(self.pause)
        r.raise_for_status()
        if not r.text.lower().startswith("date"):
            raise ValueError(f"Stooq did not return CSV for {symbol} (check STOOQ_API_KEY): {r.text[:120]!r}")
        df = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"], index_col="Date")
        df = df.rename(columns=str.lower)
        # Stooq prices are already adjusted for splits and dividends.
        df["adj_close"] = df["close"]
        return _standardise(df)


class FredProvider:
    """FRED macro series. Returns a Series, not OHLC bars.

    With an API key it uses the official JSON API (api.stlouisfed.org). Without one it falls
    back to the public keyless CSV download (fred.stlouisfed.org/graph/fredgraph.csv), which
    serves the same latest-vintage data.
    """

    name = "fred"
    URL = "https://api.stlouisfed.org/fred/series/observations"
    CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key

    def fetch_series(self, series_id: str, start: str | None = None) -> pd.Series:
        if self.api_key:
            params = {"series_id": series_id, "api_key": self.api_key, "file_type": "json"}
            if start:
                params["observation_start"] = start
            r = requests.get(self.URL, params=params, timeout=30)
            r.raise_for_status()
            obs = pd.DataFrame(r.json()["observations"])
            s = pd.to_numeric(obs["value"].replace(".", np.nan), errors="coerce")
            s.index = pd.to_datetime(obs["date"])
        else:
            r = requests.get(self.CSV_URL, params={"id": series_id}, timeout=60)
            r.raise_for_status()
            if not r.text.startswith("observation_date"):
                raise ValueError(f"FRED did not return CSV for {series_id}: {r.text[:120]!r}")
            raw = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True)
            s = pd.to_numeric(raw[series_id], errors="coerce")
            s = s.loc[start:] if start else s
        s.index.name = "date"
        return s.dropna().rename(series_id)


class CSVProvider(Provider):
    """Read your own files: <folder>/<SYMBOL>.csv with Date/Open/High/Low/Close[/Adj Close]/Volume."""

    name = "csv"

    def __init__(self, folder: str):
        self.folder = folder

    def fetch(self, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        df = pd.read_csv(f"{self.folder}/{symbol}.csv")
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df = df.set_index("date")
        df = _standardise(df)
        return df.loc[start:end] if (start or end) else df


class SyntheticProvider(Provider):
    """Random-walk prices with mild trend persistence, for offline tests and demos only."""

    name = "synthetic"

    def __init__(self, seed: int = 7, start: str = "2004-01-01", end: str = "2025-12-31"):
        self.seed = seed
        self.start, self.end = start, end

    def fetch(self, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        # Always generate the same full path, then slice, so repeated requests agree.
        rng = np.random.default_rng(zlib.crc32(f"{symbol}:{self.seed}".encode()))
        dates = pd.bdate_range(self.start, self.end)
        n = len(dates)
        vol = rng.uniform(0.12, 0.35) / np.sqrt(252)
        drift = rng.uniform(0.03, 0.08) / 252
        # A weak, slowly varying drift gives a little momentum to find (not a lot).
        regime = np.zeros(n)
        shocks = rng.normal(0, vol * 0.01, n)
        for i in range(1, n):
            regime[i] = 0.99 * regime[i - 1] + shocks[i]
        rets = drift + regime + rng.normal(0, vol, n)
        close = 50 * np.exp(np.cumsum(rets))
        gap = rng.normal(0, vol * 0.3, n)
        open_ = close * np.exp(-rets + gap)  # open between previous close and close
        open_[0] = close[0]
        hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol * 0.5, n)))
        lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol * 0.5, n)))
        df = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "adj_close": close,
                           "volume": rng.integers(1e5, 5e6, n).astype(float)}, index=dates)
        return _standardise(df).loc[start:end]


def make_provider(name: str, settings=None, **kwargs) -> Provider:
    from ..config import Settings

    secret = Settings.secret
    name = name.lower()
    if name == "yahoo":
        return YahooProvider(**kwargs)
    if name == "tiingo":
        return TiingoProvider(kwargs.pop("api_key", None) or secret("TIINGO_API_KEY"), **kwargs)
    if name == "stooq":
        return StooqProvider(kwargs.pop("api_key", None) or secret("STOOQ_API_KEY"), **kwargs)
    if name == "csv":
        return CSVProvider(**kwargs)
    if name == "synthetic":
        return SyntheticProvider(**kwargs)
    raise ValueError(f"Unknown provider {name!r}")
