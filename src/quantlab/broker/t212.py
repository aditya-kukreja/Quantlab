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
        """Open positions (limit: 1 request / 1 s)."""
        return pd.DataFrame(self._get("/equity/positions"))

    def pending_orders(self) -> pd.DataFrame:
        return pd.DataFrame(self._get("/equity/orders"))

    # --- metadata ------------------------------------------------------------------
    def instruments(self) -> pd.DataFrame:
        """Every tradeable instrument with its T212 ticker (limit: 1 request / 50 s). Cache it."""
        return pd.DataFrame(self._get("/equity/metadata/instruments"))

    def exchanges(self) -> list:
        return self._get("/equity/metadata/exchanges")
