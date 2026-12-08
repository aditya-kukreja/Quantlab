from .instruments import Instrument, InstrumentBook, infer_instrument
from .market import MarketData, convert_to_base
from .providers import (CSVProvider, FredProvider, StooqProvider, SyntheticProvider,
                        TiingoProvider, YahooProvider, make_provider)
from .store import DataStore
from .universe import UNIVERSES, get_universe
from .validate import compare_sources, validate_bars, validate_many


def load_market_data(universe, start=None, end=None, provider: str | None = None, settings=None,
                     refresh: bool = False, calendar: str = "union", report_issues: bool = True):
    """One-call loader: universe name or list -> validated MarketData (cached locally)."""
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
    return MarketData.from_frames(frames, InstrumentBook.from_project(settings.root), calendar=calendar)


__all__ = [
    "Instrument", "InstrumentBook", "infer_instrument", "MarketData", "convert_to_base",
    "CSVProvider", "FredProvider", "StooqProvider", "SyntheticProvider", "TiingoProvider",
    "YahooProvider", "make_provider", "DataStore", "UNIVERSES", "get_universe",
    "compare_sources", "validate_bars", "validate_many", "load_market_data",
]
