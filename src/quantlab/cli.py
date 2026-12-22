"""Command line: quantlab <command> --help

  quantlab fetch     --universe us_sectors --start 2005-01-01
  quantlab validate  --universe us_sectors
  quantlab backtest  xs_momentum --universe us_sectors -p lookback=126 -p top_n=3 --benchmark SPY
  quantlab sweep     xs_momentum --universe us_sectors -g lookback=63,126,252 -g top_n=2,3,4
  quantlab walkforward xs_momentum --universe us_sectors -g lookback=63,126,252 --train-years 5
  quantlab ic        momentum --universe us_sectors --lookback 126
  quantlab plan      xs_momentum --universe us_sectors --capital 5000   # dry-run orders
  quantlab collect   --universe us_sectors --interval 1h                 # build intraday history
  quantlab idea      "Sector momentum with trend filter"
  quantlab strategies
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
import sys

import pandas as pd


def _parse_value(text: str):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _parse_kv(items: list[str] | None, multi: bool = False) -> dict:
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        out[key.strip()] = [_parse_value(v) for v in value.split(",")] if multi else _parse_value(value)
    return out


def _load(args, settings):
    from .data import load_market_data
    md = load_market_data(args.universe, args.start, args.end, provider=args.provider, settings=settings,
                          base_currency=getattr(args, "base", None))
    return md


def _benchmark(args, settings, md):
    if not getattr(args, "benchmark", None):
        return None
    from .data import load_market_data
    if args.benchmark in md.symbols:
        return md.close[args.benchmark].pct_change(fill_method=None).fillna(0)
    bm = load_market_data([args.benchmark], args.start, args.end, provider=args.provider,
                          settings=settings, report_issues=False, base_currency=getattr(args, "base", None))
    return bm.close[args.benchmark].pct_change(fill_method=None).fillna(0)


def _plan(args, settings) -> int:
    from pathlib import Path

    from .backtest import T212CostModel
    from .data import load_market_data
    from .live import holdings_to_symbols, plan_rebalance
    from .strategies import get_strategy

    account_ccy = settings.general["account_currency"]
    md = load_market_data(args.universe, args.start, args.end, provider=args.provider, settings=settings,
                          base_currency=args.base or account_ccy)
    strat = get_strategy(args.strategy)(**_parse_kv(args.param))
    weights = strat.generate_weights(md)

    holdings, cash = None, args.cash
    if args.t212:
        from .broker import T212Client
        client = T212Client.from_env()
        positions = client.positions_table()
        managed, unmanaged = holdings_to_symbols(positions, md.instruments, md.symbols)
        holdings = pd.concat([managed, unmanaged.assign(symbol=None)], ignore_index=True)
        if cash is None:
            cash = client.cash_available()
        print(f"Trading 212 ({client.env}): {len(managed)} managed positions, cash {cash:,.2f}")
    elif args.holdings:
        holdings = pd.read_csv(args.holdings)
    if cash is None:
        held = 0.0
        if holdings is not None and len(holdings):
            px = md.close.ffill().iloc[-1]
            held = float((holdings.set_index("symbol")["quantity"] * px).dropna().sum())
        cash = max((args.capital or 0.0) - held, 0.0)

    b = settings.backtest
    plan = plan_rebalance(md, weights, holdings, cash=cash, capital=args.capital,
                          cost_model=T212CostModel.from_settings(settings),
                          rebalance_band=b["rebalance_band"], min_trade_value=b["min_trade_value"],
                          fractional_shares=b["fractional_shares"])
    print(repr(strat))
    show = plan.rebalance_due or args.force
    print(plan.summary(show_orders=show))
    if args.save and show and not plan.orders.empty:
        out = Path(settings.runs_dir) / "plans"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{plan.data_date.date()}_{strat.name}.csv"
        plan.orders.to_csv(path, index=False)
        print(f"Saved {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    from .config import load_settings

    parser = argparse.ArgumentParser(prog="quantlab", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def data_args(p):
        p.add_argument("--universe", "-u", default="us_sectors", help="universe name or SYM1,SYM2")
        p.add_argument("--start", default="2005-01-01")
        p.add_argument("--end", default=None)
        p.add_argument("--provider", default=None, help="yahoo | tiingo | stooq | synthetic")
        p.add_argument("--base", default=None, metavar="CCY",
                       help="express all prices in this currency (e.g. GBP) so results include FX moves")

    p = sub.add_parser("fetch", help="download and cache data")
    data_args(p)
    p.add_argument("--refresh", action="store_true")

    p = sub.add_parser("validate", help="data quality report")
    data_args(p)
    p.add_argument("--refresh", action="store_true")

    for name in ("backtest", "sweep", "walkforward"):
        p = sub.add_parser(name)
        p.add_argument("strategy")
        data_args(p)
        p.add_argument("--benchmark", "-b", default=None)
        p.add_argument("-p", "--param", action="append", help="fixed param key=value")
        if name != "backtest":
            p.add_argument("-g", "--grid", action="append", help="key=v1,v2,v3")
        if name == "walkforward":
            p.add_argument("--train-years", type=float, default=5)
            p.add_argument("--test-years", type=float, default=1)
            p.add_argument("--anchored", action="store_true")
        if name == "backtest":
            p.add_argument("--note", default="")
            p.add_argument("--no-save", action="store_true")
        p.add_argument("--fill", default=None, choices=["next_open", "next_close"])
        p.add_argument("--cost-mult", type=float, default=1.0, help="stress costs, e.g. 2.0")

    p = sub.add_parser("plan", help="dry run: the orders a strategy would place at the next session")
    p.add_argument("strategy")
    data_args(p)
    p.add_argument("-p", "--param", action="append", help="strategy param key=value")
    p.add_argument("--capital", type=float, default=None, help="sleeve size in account currency")
    p.add_argument("--cash", type=float, default=None, help="cash available (default: --capital minus holdings)")
    p.add_argument("--holdings", default=None, help="CSV with columns symbol,quantity")
    p.add_argument("--t212", action="store_true", help="read holdings and cash from Trading 212 (read-only)")
    p.add_argument("--save", action="store_true", help="also write the order list to runs/plans/")
    p.add_argument("--force", action="store_true", help="show orders even on a day with no rebalance due")

    p = sub.add_parser("collect", help="append recent intraday bars to the local cache")
    data_args(p)
    p.add_argument("--interval", default="1h", choices=["1h", "30m", "15m", "5m", "1m"])

    p = sub.add_parser("ic", help="information coefficient of a simple signal")
    p.add_argument("signal", choices=["momentum", "reversal", "rsi", "low_vol"])
    data_args(p)
    p.add_argument("--lookback", type=int, default=126)

    p = sub.add_parser("idea", help="create a hypothesis journal entry")
    p.add_argument("title")

    sub.add_parser("strategies", help="list available strategies")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    settings = load_settings()
    pd.set_option("display.width", 160)

    if args.cmd == "strategies":
        from .strategies import REGISTRY
        for name, cls in REGISTRY.items():
            print(f"{name:18s} {cls.description}\n{'':18s} defaults: {cls.default_params}")
        return 0

    if args.cmd == "idea":
        from .research import new_idea
        print(new_idea(args.title, settings.root / "research" / "ideas"))
        return 0

    if args.cmd in ("fetch", "validate"):
        from .data import DataStore, get_universe, make_provider, validate_many
        store = DataStore(settings.data_dir, make_provider(args.provider or settings.general["default_provider"]))
        frames = store.get_many(get_universe(args.universe), args.start, args.end,
                                refresh=getattr(args, "refresh", False))
        for sym, df in frames.items():
            print(f"{sym:10s} {df.index.min().date()} -> {df.index.max().date()}  {len(df):6d} bars")
        if args.cmd == "validate":
            issues = validate_many(frames)
            print("\nNo issues found." if issues.empty else "\n" + issues.to_string(index=False))
        return 0

    if args.cmd == "collect":
        from .data import get_universe
        from .data.intraday import collect_intraday
        report = collect_intraday(get_universe(args.universe), settings.data_dir, interval=args.interval)
        print(report.to_string(index=False))
        return 0

    if args.cmd == "plan":
        return _plan(args, settings)

    md = _load(args, settings)

    if args.cmd == "ic":
        from . import features as F
        from .research import ic_summary
        sig = {"momentum": lambda: F.momentum(md.close, args.lookback, 5),
               "reversal": lambda: -F.momentum(md.close, 5),
               "rsi": lambda: -F.rsi(md.close, 2),
               "low_vol": lambda: -F.realized_vol(md.close, args.lookback)}[args.signal]()
        print(ic_summary(sig, md, min_assets=min(5, len(md.symbols))).round(3).to_string())
        return 0

    from .backtest import Backtester, T212CostModel, save_run, sweep, walk_forward
    from .strategies import get_strategy

    overrides = {}
    if args.fill:
        overrides["fill"] = args.fill
    cm = T212CostModel.from_settings(settings)
    if args.cost_mult != 1.0:
        cm.fx_fee *= args.cost_mult
        cm.uk_stamp_duty *= args.cost_mult
        cm.slippage_bps = {k: v * args.cost_mult for k, v in cm.slippage_bps.items()}
    bt = Backtester.from_settings(settings, cost_model=cm, **overrides)
    cls = get_strategy(args.strategy)
    fixed = _parse_kv(args.param)
    bench = _benchmark(args, settings, md)

    if args.cmd == "backtest":
        strat = cls(**fixed)
        res = bt.run(md, strat.generate_weights(md))
        print(repr(strat))
        print(res.summary(bench).to_string())
        if not args.no_save:
            folder = save_run(res, cls.name, strat.params, settings.runs_dir,
                              universe=str(args.universe), benchmark=bench, note=args.note)
            print(f"\nSaved to {folder}")
        return 0

    grid = _parse_kv(args.grid, multi=True)
    if not grid:
        print("Give at least one -g key=v1,v2", file=sys.stderr)
        return 2
    if args.cmd == "sweep":
        table = sweep(cls, md, grid, bt, fixed=fixed)
        print(table.round(3).to_string(index=False))
        return 0
    if args.cmd == "walkforward":
        wf = walk_forward(cls, md, grid, bt, args.train_years, args.test_years, args.anchored, fixed=fixed)
        print(wf.folds.round(3).to_string(index=False))
        from .backtest import format_metrics
        print("\nStitched out-of-sample performance:")
        print(format_metrics(wf.metrics(bench)).to_string())
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
