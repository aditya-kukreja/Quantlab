"""Read-only Trading 212 client (Phase 1). Order placement arrives in Phase 2.

Docs: https://docs.trading212.com  (v0, beta). Auth is HTTP Basic: API key as
username, API secret as password. Rate limits are per account, so calls here
are deliberately sparse.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

BASE_URLS = {"demo": "https://demo.trading212.com/api/v0", "live": "https://live.trading212.com/api/v0"}


class T212Client:
    def __init__(self, api_key: str, api_secret: str, env: str = "demo", timeout: int = 20):
        if env not in BASE_URLS:
            raise ValueError("env must be 'demo' or 'live'")
        self.base = BASE_URLS[env]
        self.env = env
        self.session = requests.Session()
        self.session.auth = (api_key, api_secret)
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> "T212Client":
        from ..config import Settings, load_settings
        load_settings()
        key, secret = Settings.secret("T212_API_KEY"), Settings.secret("T212_API_SECRET")
        if not key or not secret:
            raise ValueError("Set T212_API_KEY and T212_API_SECRET in .env")
        return cls(key, secret, Settings.secret("T212_ENV") or "demo")

    def _get(self, path: str, params: dict | None = None, retries: int = 2):
        for attempt in range(retries + 1):
            r = self.session.get(self.base + path, params=params, timeout=self.timeout)
            if r.status_code == 429 and attempt < retries:
                reset = r.headers.get("x-ratelimit-reset")
                wait = max(1.0, float(reset) - time.time()) if reset and reset.isdigit() else 5.0
                time.sleep(min(wait, 60))
                continue
            r.raise_for_status()
            return r.json()

    # --- account -------------------------------------------------------------------
    def account_summary(self) -> dict:
        """Cash, invested value and totals (limit: 1 request / 5 s)."""
        return self._get("/equity/account/summary")

    def positions(self) -> pd.DataFrame:
        """Open positions as returned by the API (limit: 1 request / 1 s)."""
        return pd.DataFrame(self._get("/equity/positions"))

    def positions_table(self) -> pd.DataFrame:
        """Open positions flattened to one row each (see `parse_positions`)."""
        return parse_positions(self._get("/equity/positions"))

    def cash_available(self) -> float:
        """Cash free to trade, in the account currency."""
        return float(parse_summary(self.account_summary())["cash_available"])

    def pending_orders(self) -> pd.DataFrame:
        return pd.DataFrame(self._get("/equity/orders"))

    # --- metadata ------------------------------------------------------------------
    def instruments(self) -> pd.DataFrame:
        """Every tradeable instrument with its T212 ticker (limit: 1 request / 50 s). Cache it."""
        return pd.DataFrame(self._get("/equity/metadata/instruments"))

    def exchanges(self) -> list:
        return self._get("/equity/metadata/exchanges")


POSITION_COLUMNS = ["t212_ticker", "name", "currency", "quantity", "avg_price", "current_price", "value"]


def parse_positions(payload: list[dict]) -> pd.DataFrame:
    """Flatten GET /equity/positions into: t212_ticker, name, currency (instrument's), quantity,
    avg_price and current_price (instrument currency), value (current value, account currency)."""
    rows = []
    for p in payload or []:
        inst = p.get("instrument") or {}
        wallet = p.get("walletImpact") or {}
        rows.append({
            "t212_ticker": inst.get("ticker") or p.get("ticker"),
            "name": inst.get("name"),
            "currency": inst.get("currency"),
            "quantity": float(p.get("quantity") or 0.0),
            "avg_price": p.get("averagePricePaid", p.get("averagePrice")),
            "current_price": p.get("currentPrice"),
            "value": wallet.get("currentValue"),
        })
    return pd.DataFrame(rows, columns=POSITION_COLUMNS)


def parse_summary(payload: dict) -> dict:
    """Pick the numbers a rebalance needs out of GET /equity/account/summary."""
    cash = payload.get("cash") or {}
    return {
        "currency": payload.get("currency"),
        "cash_available": float(cash.get("availableToTrade") or 0.0),
        "cash_reserved": float(cash.get("reservedForOrders") or 0.0),
        "invested_value": float((payload.get("investments") or {}).get("currentValue") or 0.0),
        "total_value": float(payload.get("totalValue") or 0.0),
    }
