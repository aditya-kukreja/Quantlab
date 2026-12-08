# quantlab: notes for Claude

Mid-frequency (2-day to multi-week holding) research and backtesting toolkit for a personal
Trading 212 portfolio (GBP account). Long-only stocks and ETFs, because the Trading 212 API only
supports Invest and Stocks ISA accounts. The full plan lives in the owner's Claude doc
"Mid-Frequency Trading Toolkit — Plan".

## Setup in a session

```bash
pip install -e ".[dev]"
pytest                                 # 12 tests should pass
python examples/quickstart.py --offline
```

API keys come from environment variables (or `.env`, which is git-ignored):
`TIINGO_API_KEY`, `FRED_API_KEY`, `STOOQ_API_KEY`, `T212_ENV` (keep `demo`), `T212_API_KEY`, `T212_API_SECRET`.
Never commit keys. Never use live Trading 212 keys in a cloud session.

Network domains the cloud environment needs: `query1.finance.yahoo.com`, `query2.finance.yahoo.com`,
`fc.yahoo.com`, `api.tiingo.com`, `api.stlouisfed.org`, `stooq.com`, `demo.trading212.com`.

## Rules that must not be broken

- No lookahead: strategies output target weights decided at the close of day t; the engine fills at
  the next session. Keep `tests/test_core.py::test_signals_are_causal` passing for every strategy.
- Costs stay on by default (Trading 212 FX fee 0.15% each way on non-GBP, 0.5% UK stamp duty on LSE share buys).
- The same `generate_weights()` must serve backtest and live trading.
- No order placement against the live environment without the owner's explicit go-ahead.

## Status

Phase 1 code is written and tested on synthetic data only. The data providers have never run
against the real services (the first workspace had no internet).

## Next tasks

1. Test every provider against real data (Yahoo, Tiingo, Stooq, FRED); fix parsing bugs.
   Stooq's API key parameter name is a guess (`StooqProvider.KEY_PARAM`); confirm it.
   Yahoo may block cloud IPs; if so, make Tiingo the default for US symbols.
2. Run `quantlab fetch` and `quantlab validate` on `us_sectors`, `global_assets` and `uk_etfs`;
   check LSE pence-to-pound conversion on real `.L` data.
3. Run the quickstart and the example strategies on real data; save the tearsheets.
4. Add an intraday provider (Yahoo hourly bars, last 730 days) and a daily collection job that
   appends new bars to the cache, so intraday history builds up over time.
5. Verify the read-only `T212Client` against the demo account; cache `instruments()` and
   map universe symbols to Trading 212 tickers in `config/instruments.csv`.
6. Phase 2 (only when asked): order placement, daily rebalance job, reconciliation, on demo.
