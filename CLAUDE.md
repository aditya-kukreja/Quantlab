# quantlab: notes for Claude

Mid-frequency (2-day to multi-week holding) research and backtesting toolkit for a personal
Trading 212 portfolio (GBP account). Long-only stocks and ETFs, because the Trading 212 API only
supports Invest and Stocks ISA accounts. The full plan lives in the owner's Claude doc
"Mid-Frequency Trading Toolkit — Plan".

## Setup in a session

```bash
pip install -e ".[dev]"
pytest                                 # 14 tests should pass
python examples/quickstart.py --offline
```

API keys come from environment variables (or `.env`, which is git-ignored):
`TIINGO_API_KEY`, `FRED_API_KEY`, `STOOQ_API_KEY`, `T212_ENV` (keep `demo`), `T212_API_KEY`, `T212_API_SECRET`.
Never commit keys. Never use live Trading 212 keys in a cloud session.

Network domains the cloud environment needs: `query1.finance.yahoo.com`, `query2.finance.yahoo.com`,
`fc.yahoo.com`, `api.tiingo.com`, `api.stlouisfed.org`, `fred.stlouisfed.org`, `stooq.com`,
`demo.trading212.com`. The personal cloud environment "quantlab" has these allowed.

## Rules that must not be broken

- No lookahead: strategies output target weights decided at the close of day t; the engine fills at
  the next session. Keep `tests/test_core.py::test_signals_are_causal` passing for every strategy.
- Costs stay on by default (Trading 212 FX fee 0.15% each way on non-GBP, 0.5% UK stamp duty on LSE share buys).
- The same `generate_weights()` must serve backtest and live trading.
- No order placement against the live environment without the owner's explicit go-ahead.

## Status

Phase 1 code is written and tested. Providers checked against real services on 2026-12-08:

- Yahoo works from cloud IPs and stays the default. Fixed: Yahoo's Adj Close under-applies
  dividends ~100x on GBp-quoted LSE lines, so quantlab rebuilds adj_close from close + dividends
  (matches Yahoo exactly on USD/GBP lines). Phantom zero-volume bars (quotes leaking from another
  currency line, ~GBPUSD-sized spikes) are dropped by `clean_bars()`; today's unfinished bar is dropped.
  Pence-to-pound conversion confirmed on real `.L` data (VOD.L 1.09, ISF.L 10.7).
  Known gap: Yahoo has no LSE dividends before ~2013, so earlier UK total returns are understated.
- FRED works keyless via the public CSV (fred.stlouisfed.org); the API path still needs `FRED_API_KEY`.
- Tiingo: skipped at the owner's request (no valid key). It authenticates with the
  `Authorization: Token` header; parsing is untested on real data.
- Stooq is unreachable from the cloud environment (TLS reset at the egress); `KEY_PARAM` unconfirmed.
- Real-data backtests of all five strategies on us_sectors and uk_etfs: `reports/2026-12-08_real_data/`.
- Portfolio construction layer (`quantlab.portfolio`, strategy `constructed`) added and compared on
  real data (`reports/portfolio_construction.csv`): risk-based sizing cuts vol and drawdown and
  lifts Sharpe for buy-and-hold and trend on uk_etfs; it does not rescue xs_momentum, and weekly
  re-sizing adds turnover (worst for HRP on USD ETFs). Unlevered, lower risk also means lower CAGR.

## Next tasks

1. Stooq from a network that can reach it (confirm `StooqProvider.KEY_PARAM`). Tiingo skipped.
2. (done) fetch/validate on us_sectors, global_assets, uk_etfs.
3. (done) quickstart, my_strategy and all CLI strategies on real data: `reports/2026-12-08_real_data/`.
4. Add an intraday provider (Yahoo hourly bars, last 730 days) and a daily collection job that
   appends new bars to the cache, so intraday history builds up over time.
5. Verify the read-only `T212Client` against the demo account; cache `instruments()` and
   map universe symbols to Trading 212 tickers in `config/instruments.csv`.
6. Phase 2 (only when asked): order placement, daily rebalance job, reconciliation, on demo.
