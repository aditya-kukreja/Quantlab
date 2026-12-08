"""Instrument metadata: currency, asset type and region drive the cost model.

Rules are inferred from the Yahoo-style symbol and can be overridden in
config/instruments.csv (columns: symbol,currency,asset_type,region,t212_ticker,aim,price_unit).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Yahoo suffix -> (currency, region)
SUFFIX_MAP = {
    ".L": ("GBP", "UK"),
    ".IL": ("USD", "UK"),   # LSE international order book
    ".DE": ("EUR", "EU"),
    ".F": ("EUR", "EU"),
    ".PA": ("EUR", "EU"),
    ".AS": ("EUR", "EU"),
    ".MI": ("EUR", "EU"),
    ".MC": ("EUR", "EU"),
    ".SW": ("CHF", "EU"),
    ".TO": ("CAD", "CA"),
}

# A short list of common ETFs so the cost model knows they are exempt from stamp duty.
KNOWN_ETFS = {
    # US
    "SPY", "IVV", "VOO", "QQQ", "IWM", "DIA", "EFA", "EEM", "VEA", "VWO", "TLT", "IEF", "SHY",
    "LQD", "HYG", "TIP", "GLD", "IAU", "SLV", "DBC", "USO", "VNQ", "BIL", "AGG", "BND", "GSG",
    "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY", "MTUM", "QUAL",
    "USMV", "VLUE", "SIZE", "SMH", "SOXX", "XBI", "KRE", "ARKK",
    # LSE-listed
    "VUSA.L", "VUAG.L", "VWRL.L", "VWRP.L", "ISF.L", "CSP1.L", "EQQQ.L", "VFEM.L", "IGLT.L",
    "SGLN.L", "VMID.L", "VUKE.L", "IUKD.L", "INRG.L", "SEMI.L", "IWDA.L", "SSLN.L", "IDTL.L",
}


@dataclass(frozen=True)
class Instrument:
    symbol: str
    currency: str
    asset_type: str        # "etf" | "stock" | "index" | "fx" | "crypto" | "future"
    region: str            # "US" | "UK" | "EU" | ...
    t212_ticker: str | None = None
    aim: bool = False      # AIM shares are exempt from UK stamp duty
    price_unit: float = 1.0  # 0.01 when a source quotes in pence (GBp)

    @property
    def is_uk_stock(self) -> bool:
        return self.region == "UK" and self.asset_type == "stock"


def infer_instrument(symbol: str) -> Instrument:
    s = symbol.upper()
    if s.startswith("^"):
        return Instrument(symbol, "USD", "index", "US")
    if s.endswith("=X"):
        return Instrument(symbol, s[3:6] if len(s) >= 8 else "USD", "fx", "FX")
    if s.endswith("=F"):
        return Instrument(symbol, "USD", "future", "US")
    if s.endswith("-USD"):
        return Instrument(symbol, "USD", "crypto", "CRYPTO")
    currency, region = "USD", "US"
    for suffix, (cur, reg) in SUFFIX_MAP.items():
        if s.endswith(suffix):
            currency, region = cur, reg
            break
    asset_type = "etf" if s in KNOWN_ETFS else "stock"
    return Instrument(symbol, currency, asset_type, region, t212_ticker=_guess_t212(s, region))


def _guess_t212(symbol: str, region: str) -> str | None:
    """Best-effort guess of the T212 ticker. Confirm against /api/v0/equity/metadata/instruments."""
    if region == "US":
        return f"{symbol.replace('-', '.')}_US_EQ"
    if region == "UK":
        return f"{symbol[:-2]}l_EQ"
    return None


class InstrumentBook:
    """Lookup with overrides from config/instruments.csv."""

    def __init__(self, overrides: pd.DataFrame | None = None):
        self._overrides: dict[str, Instrument] = {}
        if overrides is not None and not overrides.empty:
            for row in overrides.to_dict("records"):
                base = infer_instrument(row["symbol"])
                self._overrides[row["symbol"]] = Instrument(
                    symbol=row["symbol"],
                    currency=row.get("currency") or base.currency,
                    asset_type=row.get("asset_type") or base.asset_type,
                    region=row.get("region") or base.region,
                    t212_ticker=row.get("t212_ticker") or base.t212_ticker,
                    aim=bool(row.get("aim", False)) if pd.notna(row.get("aim", False)) else False,
                    price_unit=float(row.get("price_unit") or 1.0),
                )

    @classmethod
    def from_project(cls, root: Path) -> "InstrumentBook":
        path = root / "config" / "instruments.csv"
        if path.exists():
            return cls(pd.read_csv(path).where(lambda d: d.notna(), None))
        return cls()

    def get(self, symbol: str) -> Instrument:
        return self._overrides.get(symbol) or infer_instrument(symbol)

    def __getitem__(self, symbol: str) -> Instrument:
        return self.get(symbol)
