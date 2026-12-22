"""Template for your own idea. Copy this file, change generate_weights, run it.

    python examples/my_strategy.py            # real data (Yahoo)
    python examples/my_strategy.py --offline  # synthetic data
"""
import sys

import numpy as np
import pandas as pd

from quantlab import features as F
from quantlab import load_settings
from quantlab.backtest import Backtester, save_run
from quantlab.data import MarketData, load_market_data
from quantlab.strategies import Strategy


class DualMomentumLowVol(Strategy):
    """Hypothesis (write yours here): among assets in an uptrend, the calmer ones give
    better risk-adjusted returns over the next month than the volatile ones."""

    name = "dual_momentum_low_vol"
    default_params = {"trend_sma": 200, "vol_lookback": 63, "top_n": 3, "rebalance": "M"}

    def generate_weights(self, md: MarketData) -> pd.DataFrame:
        close = md.signal_close()
        uptrend = close > F.sma(close, self.trend_sma)
        vol = F.realized_vol(close, self.vol_lookback)
        rank = vol.where(uptrend).rank(axis=1, ascending=True)      # 1 = calmest
        w = (rank <= self.top_n).astype(float) / self.top_n          # unfilled slots stay in cash
        w = w.where(F.sma(close, self.trend_sma).notna().any(axis=1), np.nan, axis=0)
        return F.apply_rebalance(w, self.rebalance)


if __name__ == "__main__":
    offline = "--offline" in sys.argv
    settings = load_settings()
    md = load_market_data("demo" if offline else "global_assets", start="2007-01-01",
                          provider="synthetic" if offline else "yahoo")
    strat = DualMomentumLowVol()
    res = Backtester.from_settings(settings).run(md, strat.generate_weights(md))
    print(res.summary().to_string())
    print("Saved:", save_run(res, strat.name, strat.params, settings.runs_dir,
                             universe="demo" if offline else "global_assets"))
