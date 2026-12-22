# quantlab

A research and backtesting toolkit for mid-frequency strategies (2 trading days to a few weeks), built to trade through Trading 212.

Phase 1 (this release) covers everything up to a trustworthy backtest: data download and caching, data validation, signal research, a daily backtester with Trading 212 costs, walk-forward testing, overfitting statistics and saved run reports. A read-only Trading 212 client is included; order placement comes in Phase 2.

## Install

```bash
cd quantlab
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env               # add API keys (optional for Yahoo)
pytest                             # 33 tests, under 10 seconds
```

Check it works without internet: `python examples/quickstart.py --offline`

## Five-minute tour

```bash
quantlab fetch -u us_sectors --start 2005-01-01          # download and cache
quantlab validate -u us_sectors                          # data quality report
quantlab ic momentum -u us_sectors --lookback 126        # does the signal predict returns?
quantlab backtest xs_momentum -u us_sectors -b SPY -p lookback=126 -p top_n=3
quantlab sweep xs_momentum -u us_sectors -g lookback=63,126,252 -g top_n=2,3,4
quantlab walkforward xs_momentum -u us_sectors -g lookback=63,126,252 -g top_n=2,3 --train-years 5
quantlab backtest xs_momentum -u us_sectors --cost-mult 2   # does it survive double costs?
quantlab backtest xs_momentum -u us_sectors --base GBP    # results in pounds, FX moves included
quantlab plan xs_momentum -u us_sectors --capital 5000    # dry run: tomorrow's orders, never sent
quantlab plan xs_momentum -u us_sectors --t212           # same, using your Trading 212 holdings (read-only)
quantlab collect -u us_sectors --interval 1h             # append hourly bars; run weekly to build history
quantlab idea "Sector momentum with trend filter"         # start a hypothesis log entry
quantlab strategies                                      # list built-in strategies
```

Each `backtest` saves a folder under `runs/` with a tearsheet PNG, trades, weights, metrics and parameters, and adds a row to `runs/index.csv`.

## How the backtest works

- The strategy decides target weights at the close of day t using data up to t.
- Orders fill at the open of t+1 (`fill = "next_open"`) or close of t+1 (`"next_close"`). There is no same-bar execution, so lookahead through the engine is impossible.
- Prices are split- and dividend-adjusted, so returns include dividends.
- Costs follow Trading 212 Invest/ISA: no commission, 0.15% FX fee each way on non-GBP instruments, 0.5% stamp duty on LSE share purchases (ETFs and AIM exempt), the PTM levy, and a slippage assumption by asset type. Edit `config/settings.toml`.
- Trades smaller than `min_trade_value` are skipped. Re-sizing a position you already hold is skipped when the weight change is below `rebalance_band`, which cuts pointless turnover; new entries and full exits always go through.
- Rebalance calendars ("W", "M", "Q") fire on the **first** trading day of each week, month or quarter. That day is knowable on the day itself, so a live run sees exactly the rebalance days the backtest saw. (A "last trading day" rule needs tomorrow's date and makes every day of an unfinished week look like a rebalance day in live trading.)
- In mixed US/UK universes, strategies compute signals on `md.signal_close()`, which forward-fills up to 5 days of holiday gaps so an asset closed for a holiday does not drop out of rankings.
- Fractional shares are on by default, as on Trading 212.

## From backtest to orders: `quantlab plan`

`plan` runs a strategy's own `generate_weights()` on data up to the latest close and prints the orders needed to reach its targets at the next session, using the same band, minimum-trade and full-exit rules as the engine. It never sends anything.

- Holdings come from `--holdings file.csv` (columns `symbol,quantity`), from Trading 212 with `--t212` (read-only; uses `T212_*` keys from `.env`), or nothing (fresh start with `--capital`).
- Only symbols in the universe are managed. Anything else in the account is listed as "not managed" and left alone.
- On days with no rebalance due it says so; `--force` shows the orders anyway. `--save` writes them to `runs/plans/`.
- Trading 212 tickers come from `config/instruments.csv`, falling back to a guess (`AAPL_US_EQ`, `VUSAl_EQ`). Check them against `T212Client.instruments()` before trading.

## Project layout

```
config/settings.toml      parameters (capital, costs, fill rule)
config/instruments.csv    overrides for currency / ETF flag / T212 ticker
.env                      API keys (never commit)
src/quantlab/
  data/        providers (yahoo, tiingo, stooq, fred, csv, synthetic), cache, validation, universes,
               intraday collection (data/intraday.py)
  features.py  causal indicators: momentum, RSI, ATR, vol, z-scores, rebalance calendars
  strategies/  Strategy base class + examples (momentum, RSI(2) reversion, trend/vol target, reversal)
  portfolio/   covariance cleaning (shrinkage, random-matrix), allocators (risk parity, HRP,
               min-variance, max-diversification), vol targeting
  backtest/    engine, T212 cost model, metrics (PSR, deflated Sharpe), sweeps, walk-forward, tearsheets
  research/    IC analysis, quantile returns, event studies, hypothesis journal
  broker/      read-only Trading 212 client and response parsing
  live/        dry-run rebalance planner (no order placement)
examples/      quickstart.py, my_strategy.py (template), portfolio_construction.py (sizing study)
notebooks/     01_research_template.ipynb
research/ideas one markdown file per hypothesis
runs/          saved backtests + index.csv (git-ignored)
data/          local price cache (git-ignored)
```

## Writing your own strategy

Copy `examples/my_strategy.py`. A strategy is a class with `default_params` and a `generate_weights(md)` method that returns a DataFrame of target weights (dates x symbols). Rules:

1. Use only data up to each row's date (the `features` helpers are all causal). `tests/test_core.py::test_signals_are_causal` shows how to check.
2. Weights are fractions of equity, non-negative, summing to at most 1. Whatever is left is cash.
3. An all-NaN row means "do not trade today". Use `features.apply_rebalance(w, "W")` for weekly rebalancing.

## Portfolio construction

A strategy decides *what* to hold and how much cash to keep. `quantlab.portfolio` decides *how
much of each pick* to hold, using only returns up to the decision close (so it stays causal):

- **Risk model**: per-asset volatility from a fast EWMA (half-life 21 days); correlations from
  a 1-year window, cleaned by Ledoit-Wolf shrinkage towards the average correlation (`shrink`) or
  Marchenko-Pastur eigenvalue clipping (`rmt`).
- **Allocators**: `equal`, `inverse_vol`, `risk_parity` (equal or signal-weighted risk budgets),
  `hrp`, `min_variance`, `max_diversification`, with an optional per-asset cap.
- **Overlay**: optional portfolio volatility target (scales exposure down, never levers up).

Wrap any strategy from the CLI or in code:

```bash
quantlab backtest constructed -u us_sectors -b SPY -p base=xs_momentum -p method=hrp
quantlab backtest constructed -p base=buy_and_hold -p method=risk_parity -p target_vol=0.10
```

`python examples/portfolio_construction.py` compares the sizing variants on real data.

## Data sources

| Provider | Key needed | Use for |
| --- | --- | --- |
| `yahoo` (default) | No | Broad coverage: LSE (`.L`), Europe, ETFs, indices, FX, crypto. Unofficial; cached and throttled. quantlab rebuilds the dividend adjustment itself (Yahoo's is wrong on pence-quoted LSE lines) and drops phantom zero-volume bars |
| `tiingo` | `TIINGO_API_KEY` (free) | Clean adjusted US stock and ETF history; use to cross-check Yahoo |
| `stooq` | `STOOQ_API_KEY` (free, from stooq.com) | Backup for UK/European data. Uses Stooq symbols such as `vod.uk` |
| `FredProvider` | Optional `FRED_API_KEY` | Macro series, e.g. `FredProvider().fetch_series("DGS10")`. Without a key it uses FRED's public CSV download |
| `csv` | No | Your own files |
| `synthetic` | No | Offline demos and tests only; its results mean nothing |

`compare_sources(a, b)` lists days where two sources disagree, and `validate_bars` flags gaps, stale prices and unexplained jumps.

LSE prices from Yahoo come in pence; the Yahoo provider converts them to pounds.

## Known limitations

- Free data has survivorship bias (delisted companies are missing). Prefer ETF universes for research; treat single-stock results with suspicion.
- Without `--base`, mixed-currency universes are simulated in each instrument's own currency. With `--base GBP`, prices are converted at daily Yahoo FX closes, so results include currency moves (and the 0.15% FX fee is still charged).
- The engine is long-only and unlevered, matching what the Trading 212 API allows on Invest/ISA accounts.
- `synthetic` data is built to contain some momentum, so strategies on it look better than they would on real data.
