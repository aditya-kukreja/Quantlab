"""Does risk-aware portfolio construction improve the example strategies on real data?

Every base strategy keeps its own picks and cash decisions; only the sizing changes.
The variant list is fixed in advance and every result is reported (no picking the winner).

    python examples/portfolio_construction.py            # real data (Yahoo)
    python examples/portfolio_construction.py --offline  # synthetic
"""
import sys
from pathlib import Path

import pandas as pd

from quantlab import load_settings
from quantlab.backtest import Backtester
from quantlab.data import load_market_data
from quantlab.strategies import Constructed, get_strategy

OFFLINE = "--offline" in sys.argv
settings = load_settings()
bt = Backtester.from_settings(settings)

UNIVERSES = ({"demo": ("SYN01", "2005-01-01")} if OFFLINE else
             {"us_sectors": ("SPY", "2005-01-01"), "global_assets": ("SPY", "2007-06-01"),
              "uk_etfs": ("VWRL.L", "2009-01-01")})
BASES = {"buy_and_hold": {}, "xs_momentum": {}, "trend_vol_target": {}}
VARIANTS = {
    "as_is": None,
    "erc_shrink": dict(method="risk_parity", cov_method="shrink"),
    "hrp": dict(method="hrp", cov_method="shrink"),
    "minvar_rmt_cap40": dict(method="min_variance", cov_method="rmt", max_weight=0.4),
    "maxdiv_shrink_cap40": dict(method="max_diversification", cov_method="shrink", max_weight=0.4),
    "erc_shrink_vol10": dict(method="risk_parity", cov_method="shrink", target_vol=0.10),
}
n_trials = len(VARIANTS)

rows = []
for uni, (bench_sym, start) in UNIVERSES.items():
    provider = "synthetic" if OFFLINE else "yahoo"
    md = load_market_data(uni, start=start, provider=provider, report_issues=False)
    bmd = load_market_data([bench_sym], start=start, provider=provider, report_issues=False)
    bench = bmd.close[bench_sym].pct_change(fill_method=None).fillna(0)
    for base, bp in BASES.items():
        for vname, cfg in VARIANTS.items():
            strat = get_strategy(base)(**bp) if cfg is None else Constructed(base=base, base_params=bp, **cfg)
            m = bt.run(md, strat.generate_weights(md)).metrics(bench, n_trials=n_trials)
            rows.append({"universe": uni, "base": base, "variant": vname, **{k: m[k] for k in (
                "cagr", "volatility", "sharpe", "max_drawdown", "calmar", "annual_turnover",
                "annual_cost_drag", "deflated_sharpe")}})
            r = rows[-1]
            print(f"{uni:13s} {base:17s} {vname:20s} CAGR {r['cagr']:6.1%}  vol {r['volatility']:5.1%}  "
                  f"Sharpe {r['sharpe']:5.2f}  maxDD {r['max_drawdown']:6.1%}  cost {r['annual_cost_drag']:5.2%}",
                  flush=True)

table = pd.DataFrame(rows)
out = Path(settings.root) / "reports" / ("portfolio_construction_offline.csv" if OFFLINE
                                         else "portfolio_construction.csv")
out.parent.mkdir(exist_ok=True)
table.to_csv(out, index=False)
print(f"\nSaved {out}")
