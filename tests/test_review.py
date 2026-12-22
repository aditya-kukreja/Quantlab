"""Tests added in the December 2026 review: live/backtest consistency, accounting,
base-currency conversion, the dry-run planner, Trading 212 parsing and intraday collection."""
import numpy as np
import pandas as pd
import pytest

from quantlab import features as F
from quantlab.backtest import Backtester, FlatCostModel
from quantlab.broker import parse_positions, parse_summary
from quantlab.data import MarketData, SyntheticProvider, convert_to_base
from quantlab.data.intraday import collect_intraday, load_intraday, standardise_intraday
from quantlab.live import holdings_to_symbols, latest_targets, plan_rebalance
from quantlab.strategies import REGISTRY, CrossSectionalMomentum


@pytest.fixture(scope="module")
def md():
    prov = SyntheticProvider(seed=3, start="2012-01-01", end="2019-12-31")
    return MarketData.from_frames({f"SYN{i:02d}": prov.fetch(f"SYN{i:02d}") for i in range(1, 9)})


# --- live / backtest consistency ---------------------------------------------------------

@pytest.mark.parametrize("cut", ["2016-03-09", "2017-06-14", "2018-11-20", "2019-07-31"])
def test_past_weights_never_depend_on_later_dates(md, cut):
    """A live run with data up to `cut` must see exactly the weights the backtest had on `cut`.
    Cut dates are mid-week and mid-month on purpose: period ends hide calendar lookahead."""
    for name, cls in REGISTRY.items():
        full = cls().generate_weights(md).loc[:cut]
        part = cls().generate_weights(md.slice(end=cut))
        pd.testing.assert_frame_equal(full.fillna(-1), part.fillna(-1), check_freq=False, obj=name)


def test_rebalance_calendar_is_decidable_on_the_day():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    weekly = F.rebalance_mask(idx, "W")
    assert weekly[weekly].index.day_of_week.unique().tolist() == [0]          # Mondays
    no_monday = idx[idx != pd.Timestamp("2024-01-15")]                        # holiday Monday
    assert F.rebalance_mask(no_monday, "W")[pd.Timestamp("2024-01-16")]       # moves to Tuesday
    # Every-N-days schedules do not shift with the start of the data.
    a = F.rebalance_mask(idx, 10)
    b = F.rebalance_mask(idx[7:], 10)
    assert a[idx[7:]].equals(b)


# --- engine ------------------------------------------------------------------------------

def test_engine_cash_and_equity_reconcile(md):
    w = CrossSectionalMomentum(top_n=3).generate_weights(md)
    bt = Backtester(cost_model=FlatCostModel(20), initial_capital=10_000)
    res = bt.run(md, w)
    t = res.trades
    cash = 10_000 - t["notional"].sum() - t["cost"].sum()
    held = (res.positions.iloc[-1] * md.close.ffill().iloc[-1]).sum()
    assert res.equity.iloc[-1] == pytest.approx(cash + held, rel=1e-9)
    assert res.costs.sum() == pytest.approx(t["cost"].sum())
    # Shares only change on trade days.
    traded_days = set(t["date"])
    changed = res.positions.diff().abs().sum(axis=1) > 1e-12
    assert set(res.positions.index[changed]) <= traded_days


def test_small_new_position_is_not_blocked_by_band():
    idx = pd.bdate_range("2024-01-01", periods=5)
    frames = {s: pd.DataFrame({"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0,
                               "adj_close": 10.0, "volume": 1e6}, index=idx) for s in ["A", "B"]}
    m = MarketData.from_frames(frames)
    w = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    w.iloc[1] = [0.985, 0.015]               # B's weight is below the 2% band
    res = Backtester(cost_model=FlatCostModel(0), initial_capital=10_000, rebalance_band=0.02,
                     min_trade_value=25).run(m, w)
    assert res.positions["B"].iloc[-1] == pytest.approx(15.0)


def test_mixed_calendar_assets_stay_in_rankings(md):
    """An asset closed for a holiday must not drop out of the momentum ranking."""
    m = md.slice()
    holiday = m.dates[1000]
    for frame in (m.open, m.high, m.low, m.close, m.raw_close):
        frame.loc[holiday, "SYN01"] = np.nan
    strat = CrossSectionalMomentum(lookback=126, skip=0, top_n=8, absolute_filter=False, rebalance="D")
    w = strat.generate_weights(m)
    after = w.loc[m.dates[1001]: m.dates[1000 + 126]]
    assert (after["SYN01"] > 0).all()


# --- base currency -----------------------------------------------------------------------

def test_convert_to_base_scales_prices_and_keeps_slicing(md):
    from quantlab.data import InstrumentBook
    book = InstrumentBook(pd.DataFrame([{"symbol": "SYN01", "currency": "GBP", "asset_type": "etf",
                                         "region": "UK"}]))
    m = MarketData(md.open, md.high, md.low, md.close, md.volume, md.raw_close, book)
    usd_per_gbp = pd.Series(1.25, index=md.dates[::2])   # sparse FX dates get forward-filled
    out = convert_to_base(m, {"USD": 1 / usd_per_gbp}, "GBP")
    assert out.close["SYN02"].iloc[-1] == pytest.approx(md.close["SYN02"].iloc[-1] / 1.25)
    assert out.close["SYN01"].equals(md.close["SYN01"])                       # already GBP
    assert out.slice("2015", "2016").extra["base_currency"] == "GBP"


# --- planner -----------------------------------------------------------------------------

def test_plan_from_cash_buys_the_targets(md):
    w = CrossSectionalMomentum(top_n=3, rebalance="D").generate_weights(md)
    plan = plan_rebalance(md, w, cash=10_000, today=md.dates[-1])
    _, target, due = latest_targets(w)
    assert due and set(plan.orders["symbol"]) == set(target[target > 0].index)
    assert (plan.orders["side"] == "BUY").all()
    assert plan.orders["trade_value"].sum() == pytest.approx(10_000 * target.sum())


def test_plan_matches_engine_trades(md):
    """The planner's order list equals what the engine trades at the next session."""
    w = CrossSectionalMomentum(top_n=3).generate_weights(md)
    bt = Backtester(cost_model=FlatCostModel(0), initial_capital=10_000, rebalance_band=0.02)
    res = bt.run(md, w)
    rebal = w.dropna(how="all").index
    d = rebal[rebal < md.dates[-2]][-1]                 # a decision with a next session
    i = md.dates.get_loc(d)
    held = res.positions.loc[d]
    holdings = pd.DataFrame({"symbol": held.index, "quantity": held.values})
    value = (held * md.close.loc[d]).sum()
    cash = res.equity.loc[d] - value
    plan = plan_rebalance(md.slice(end=d), w.loc[:d], holdings, cash=cash, today=d,
                          cost_model=FlatCostModel(0))
    engine = res.trades[res.trades["date"] == md.dates[i + 1]]
    assert set(zip(plan.orders["symbol"], plan.orders["side"])) == set(zip(engine["symbol"], engine["side"]))


def test_plan_leaves_unmanaged_holdings_alone_and_exits_fully(md):
    w = CrossSectionalMomentum(top_n=2, rebalance="D").generate_weights(md)
    _, target, _ = latest_targets(w)
    dropped = target[target == 0].index[0]
    holdings = pd.DataFrame({"symbol": [dropped, None], "quantity": [7.5, 100.0],
                             "t212_ticker": ["X_US_EQ", "TSLA_US_EQ"]})
    plan = plan_rebalance(md, w, holdings, cash=5_000, today=md.dates[-1])
    exit_row = plan.orders[plan.orders["symbol"] == dropped].iloc[0]
    assert exit_row["side"] == "SELL" and exit_row["est_quantity"] == pytest.approx(-7.5)
    assert list(plan.unmanaged["t212_ticker"]) == ["TSLA_US_EQ"]


def test_plan_warns_on_stale_data(md):
    w = CrossSectionalMomentum().generate_weights(md)
    plan = plan_rebalance(md, w, cash=1_000, today=md.dates[-1] + pd.Timedelta(days=30))
    assert any("refresh data" in x for x in plan.warnings)


# --- Trading 212 parsing -----------------------------------------------------------------

def test_parse_t212_payloads():
    payload = [{"averagePricePaid": 180.0, "createdAt": "2026-12-01T10:00:00Z", "currentPrice": 190.0,
                "instrument": {"currency": "USD", "isin": "US0378331005", "name": "Apple",
                               "ticker": "AAPL_US_EQ"},
                "quantity": 2.5, "quantityAvailableForTrading": 2.5, "quantityInPies": 0,
                "walletImpact": {"currency": "GBP", "currentValue": 375.2, "fxImpact": -1.1,
                                 "totalCost": 355.0, "unrealizedProfitLoss": 20.2}}]
    pos = parse_positions(payload)
    assert pos.loc[0, "t212_ticker"] == "AAPL_US_EQ" and pos.loc[0, "value"] == 375.2
    from quantlab.data import InstrumentBook
    managed, unmanaged = holdings_to_symbols(pos, InstrumentBook(), ["AAPL", "MSFT"])
    assert managed["symbol"].tolist() == ["AAPL"] and unmanaged.empty
    summ = parse_summary({"cash": {"availableToTrade": 812.5, "inPies": 0, "reservedForOrders": 10},
                          "currency": "GBP", "id": 1, "investments": {"currentValue": 375.2},
                          "totalValue": 1197.7})
    assert summ["cash_available"] == 812.5 and summ["total_value"] == 1197.7


# --- intraday ----------------------------------------------------------------------------

def _fake_bars(start, n):
    idx = pd.date_range(start, periods=n, freq="1h", tz="America/New_York")
    px = np.linspace(100, 101, n)
    return pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 1.0}, index=idx)


def test_intraday_drops_unfinished_bar_and_uses_utc():
    bars = _fake_bars("2026-12-21 09:30", 4)                    # 09:30 .. 12:30 New York
    now = pd.Timestamp("2026-12-21 17:45", tz="UTC")            # 12:45 New York
    out = standardise_intraday(bars, "1h", now)
    assert len(out) == 3 and out.index[0] == pd.Timestamp("2026-12-21 14:30")


def test_collect_appends_without_duplicates(tmp_path):
    calls = iter([_fake_bars("2026-12-21 09:30", 5), _fake_bars("2026-12-21 11:30", 5)])
    now = pd.Timestamp("2026-12-23", tz="UTC")
    first = collect_intraday(["SPY"], tmp_path, "1h", fetch=lambda s, i: next(calls), pause=0, now=now)
    second = collect_intraday(["SPY"], tmp_path, "1h", fetch=lambda s, i: next(calls), pause=0, now=now)
    assert first.loc[0, "new_bars"] == 5 and second.loc[0, "new_bars"] == 2
    stored = load_intraday("SPY", tmp_path, "1h", tz="America/New_York")
    assert len(stored) == 7 and stored.index.is_monotonic_increasing
    bad = collect_intraday(["NOPE"], tmp_path, "1h", fetch=lambda s, i: 1 / 0, pause=0, now=now)
    assert bad.loc[0, "error"]
