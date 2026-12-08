"""Strategy interface.

A strategy turns MarketData into target weights. It must be causal: the row
for date t may only use data up to the close of t. The engine then executes
that row at the next session, so there is no way to trade on today's close
with knowledge of today's close.

To add a strategy: subclass Strategy, set `name` and `default_params`,
implement `generate_weights`, and register it in strategies/__init__.py.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

from ..data.market import MarketData


class Strategy(ABC):
    name: str = "base"
    default_params: dict = {}
    description: str = ""

    def __init__(self, **params):
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}; "
                             f"valid: {sorted(self.default_params)}")
        self.params = {**self.default_params, **params}

    def __getattr__(self, item):
        params = self.__dict__.get("params", {})
        if item in params:
            return params[item]
        raise AttributeError(item)

    @abstractmethod
    def generate_weights(self, md: MarketData) -> pd.DataFrame:
        """Return target weights (dates x symbols). All-NaN row = no rebalance that day."""

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{type(self).__name__}({args})"
