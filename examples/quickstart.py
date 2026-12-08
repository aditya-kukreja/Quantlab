"""End-to-end example: load data, test a signal, backtest, stress-test, walk forward.

Run from the project root:  python examples/quickstart.py
Use --offline to run on synthetic data (no internet or API keys needed).
"""
import sys

import pandas as pd

from quantlab import features as F
from quantlab import load_settings
from quantlab.backtest import Backtester, T212CostModel, save_run, sweep, walk_forward, format_metrics
from quantlab.data import load_market_data
from quantlab.research import event_study, ic_summary
from quantlab.strategies import CrossSectionalMomentum, RSI2MeanReversion

OFFLINE = "--offline" in sys.argv
settings = load_settings()
provider = "synthetic" if OFFLINE else "yahoo"
universe = "demo" if OFFLINE else "us_sectors"
bench_sym = "SYN01" if OFFLINE else "SPY"

# 1. Data (downloaded once, then read from the local cache)
md = load_market_data(universe, start="2005-01-01", provider=provider)
bench = load_market_data([bench_sym], start="2005-01-01", provider=provider, report_issues=False)
bench_ret = bench.close[bench_sym].pct_change(fill_method=None).fillna(0)
print(f"Loaded {len(md.symbols)} symbols, {md.dates[0].date()} to {md.dates[-1].date()}")

# 2. Does the signal predict returns over a 2-20 day horizon at all?
signal = F.momentum(md.close, lookback=126, skip=5)
print("\nMomentum signal IC by horizon:\n", ic_summary(signal, md, min_assets=5).round(3))

oversold = (F.rsi(md.close, 2) < 10) & (md.close > F.sma(md.close, 200))
print("\nAfter RSI(2) < 10 in an uptrend (avg return, entering next open):\n",
      event_study(oversold, md, horizon=10).round(4))

# 3. Backtest with Trading 212 costs, executing at the next open
bt = Backtester.from_settings(settings)
strat = CrossSectionalMomentum(lookback=126, top_n=3, rebalance="W")
res = bt.run(md, strat.generate_weights(md))
print("\n", repr(strat))
print(res.summary(bench_ret).to_string())

# 4. Stress test: does it survive double costs and monthly rebalancing?
cm2 = T212CostModel.from_settings(settings)
cm2.fx_fee *= 2
cm2.slippage_bps = {k: v * 2 for k, v in cm2.slippage_bps.items()}
for label, s, b in [("2x costs", strat, Backtester.from_settings(settings, cost_model=cm2)),
                    ("monthly", CrossSectionalMomentum(lookback=126, top_n=3, rebalance="M"), bt)]:
    m = b.run(md, s.generate_weights(md)).metrics()
    print(f"{label:10s} Sharpe {m['sharpe']:.2f}  CAGR {m['cagr']:.1%}  cost drag {m['annual_cost_drag']:.2%}")

# 5. Is the result a lucky parameter, or a plateau?
grid = {"lookback": [63, 126, 189, 252], "top_n": [2, 3, 4]}
print("\nParameter sweep:\n", sweep(CrossSectionalMomentum, md, grid, bt).round(3).head(12).to_string(index=False))

# 6. Walk-forward: choose params on 5 years, trade the next year, repeat
wf = walk_forward(CrossSectionalMomentum, md, grid, bt, train_years=5, test_years=1)
print("\nWalk-forward folds:\n", wf.folds.round(2).to_string(index=False))
print("\nOut-of-sample:\n", format_metrics(wf.metrics(bench_ret))[["cagr", "sharpe", "max_drawdown",
                                                                     "deflated_sharpe"]].to_string())

# 7. Save the run (tearsheet, trades, metrics) and log it in runs/index.csv
folder = save_run(res, strat.name, strat.params, settings.runs_dir, universe=universe,
                  benchmark=bench_ret, note="quickstart")
print(f"\nSaved run to {folder}")

# Also try the short-holding-period example
rsi = RSI2MeanReversion(entry=10, max_hold=10, max_positions=4)
print("\nRSI(2) mean reversion:\n", rsi.params)
print(bt.run(md, rsi.generate_weights(md)).summary(bench_ret)[["cagr", "sharpe", "max_drawdown",
                                                               "avg_holding_days", "annual_cost_drag"]])
