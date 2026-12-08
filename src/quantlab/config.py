"""Settings loader: config/settings.toml for parameters, .env for secrets."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "general": {
        "account_currency": "GBP",
        "data_dir": "data",
        "runs_dir": "runs",
        "default_provider": "yahoo",
    },
    "backtest": {
        "initial_capital": 10_000.0,
        "fill": "next_open",
        "fractional_shares": True,
        "min_trade_value": 25.0,
        "rebalance_band": 0.02,
    },
    "costs": {
        "fx_fee": 0.0015,
        "uk_stamp_duty": 0.005,
        "ptm_levy": 1.50,
        "ptm_threshold": 10_000.0,
        "slippage_bps_us_etf": 2.0,
        "slippage_bps_us_stock": 5.0,
        "slippage_bps_uk_etf": 8.0,
        "slippage_bps_uk_stock": 10.0,
        "slippage_bps_other": 15.0,
    },
}


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: cwd) to the folder holding config/settings.toml."""
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "config" / "settings.toml").exists():
            return p
    return here


def load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _merge(base: dict, override: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class Settings:
    root: Path
    raw: dict = field(default_factory=dict)

    @property
    def general(self) -> dict:
        return self.raw["general"]

    @property
    def backtest(self) -> dict:
        return self.raw["backtest"]

    @property
    def costs(self) -> dict:
        return self.raw["costs"]

    @property
    def data_dir(self) -> Path:
        return self.root / self.general["data_dir"]

    @property
    def runs_dir(self) -> Path:
        return self.root / self.general["runs_dir"]

    @staticmethod
    def secret(name: str) -> str | None:
        value = os.environ.get(name)
        return value or None


def load_settings(root: Path | None = None) -> Settings:
    root = find_project_root(root)
    load_dotenv(root / ".env")
    cfg_path = root / "config" / "settings.toml"
    user = tomllib.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    return Settings(root=root, raw=_merge(DEFAULTS, user))
