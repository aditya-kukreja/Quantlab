from .instruments import Instrument, InstrumentBook, infer_instrument
from .market import MarketData, convert_to_base
from .providers import (CSVProvider, FredProvider, StooqProvider, SyntheticProvider,
                        TiingoProvider, YahooProvider, make_provider)
from .store import DataStore
from .universe import UNIVERSES, get_universe
from .validate import compare_sources, validate_bars, validate_many


def fx_symbol(base: str, currency: str, provider: str = "yahoo") -> str:
    """Symbol whose price is units of `currency` per 1 `base` (Yahoo style, e.g. GBPUSD=X)."""
    return f"{base}{currency}=X"


def load_fx(currencies, base: str, store: "DataStore", start=None, end=None) -> dict:
    """{currency: Series of base-currency units per 1 unit of currency}, from a price store."""
    out = {}
    for cur in sorted(set(currencies) - {base}):
        bars = store.get(fx_symbol(base, cur), start, end)
        out[cur] = (1.0 / bars["close"]).rename(cur)
    return out


def load_market_data(universe, start=None, end=None, provider: str | None = None, settings=None,
                     refresh: bool = False, calendar: str = "union", report_issues: bool = True,
                     base_currency: str | None = None):
    """One-call loader: universe name or list -> validated MarketData (cached locally).

    base_currency: e.g. "GBP" to express every price in pounds using daily FX closes, so
    backtest P&L is what a GBP investor actually earns (currency moves included). FX rates
    come from Yahoo (or the synthetic provider in offline mode). Leave as None to keep each
    instrument in its own currency.
    """
    import logging

    from ..config import load_settings

    settings = settings or load_settings()
    provider_name = provider or settings.general["default_provider"]
    store = DataStore(settings.data_dir, make_provider(provider_name))
    symbols = get_universe(universe)
    frames = store.get_many(symbols, start, end, refresh=refresh)
    if report_issues:
        issues = validate_many(frames)
        serious = issues[issues["check"].isin(["non_positive_price", "large_move", "missing_price"])]
        if not serious.empty:
            logging.getLogger(__name__).warning(
                "Data issues found:\n%s", serious.groupby(["symbol", "check"]).size().to_string())
    md = MarketData.from_frames(frames, InstrumentBook.from_project(settings.root), calendar=calendar)
    if base_currency:
        currencies = {md.instruments[s].currency for s in md.symbols}
        if currencies - {base_currency}:
            fx_store = store if provider_name == "synthetic" else DataStore(settings.data_dir, make_provider("yahoo"))
            md = convert_to_base(md, load_fx(currencies, base_currency, fx_store, start, end), base_currency)
        else:
            md.extra["base_currency"] = base_currency
    return md


__all__ = [
    "Instrument", "InstrumentBook", "infer_instrument", "MarketData", "convert_to_base",
    "CSVProvider", "FredProvider", "StooqProvider", "SyntheticProvider", "TiingoProvider",
    "YahooProvider", "make_provider", "DataStore", "UNIVERSES", "get_universe",
    "compare_sources", "validate_bars", "validate_many", "load_market_data", "load_fx", "fx_symbol",
]
