"""Wrap any strategy with the portfolio constructor (risk-aware sizing, correlation cleaning).

    quantlab backtest constructed -u us_sectors -p base=xs_momentum -p method=hrp
    quantlab backtest constructed -p base=trend_vol_target -p "base_params={'target_vol': 0.12}"
"""
from __future__ import annotations

from dataclasses import fields

import pandas as pd

from ..data.market import MarketData
from ..portfolio import PortfolioConstructor
from .base import Strategy

_PC_DEFAULTS = {f.name: f.default for f in fields(PortfolioConstructor)}


class Constructed(Strategy):
    name = "constructed"
    description = ("Any strategy's picks, re-sized by a portfolio constructor "
                   "(risk parity / HRP / min-var..., cleaned covariance, optional vol target).")
    default_params = {"base": "xs_momentum", "base_params": None, **_PC_DEFAULTS}

    def __init__(self, **params):
        super().__init__(**params)
        from . import get_strategy
        self.base_strategy = get_strategy(self.base)(**(self.base_params or {}))
        self.constructor = PortfolioConstructor(**{k: self.params[k] for k in _PC_DEFAULTS})

    def generate_weights(self, md: MarketData) -> pd.DataFrame:
        return self.constructor.apply(md, self.base_strategy.generate_weights(md))
