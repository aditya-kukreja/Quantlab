import numpy as np
import pandas as pd
import pytest

from quantlab import features as F
from quantlab.backtest import (Backtester, FlatCostModel, T212CostModel, compute_metrics, sweep,
                               walk_forward)
from quantlab.data import DataStore, InstrumentBook, MarketData, SyntheticProvider, validate_bars
from quantlab.data.instruments import infer_instrument
from quantlab.research import ic_summary
from quantlab.strategies import REGISTRY


def make_md(prices: dict[str, list[float]], opens: dict[str, list[float]] | None = None) -> MarketData:
    idx = pd.bdate_range("2024-01-01", periods=len(next(iter(prices.values()))))
    frames = {}
    for s, c in prices.items():
        c = np.asarray(c, float)
        o = np.asarray(opens[s], float) if opens else c
        frames[s] = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                                  "close": c, "adj_close": c, "volume": 1e6}, index=idx)
    return MarketData.from_frames(frames)


@pytest.fixture(scope="module")
def demo_md():
    prov = SyntheticProvider(seed=1, start="2012-01-01", end="2020-12-31")
    frames = {f"SYN{i:02d}": prov.fetch(f"SYN{i:02d}") for i in range(1, 9)}
    return MarketData.from_frames(frames)


def test_order_executes_next_open_not_same_day():
    md = make_md({"AAA": [100, 100, 110, 121, 121]}, opens={"AAA": [100, 100, 105, 121, 121]})
    tw = pd.DataFrame(np.nan, index=md.dates, columns=["AAA"])
    tw.iloc[1] = 1.0  # decided at close of day 1
    bt = Backtester(cost_model=FlatCostModel(0), initial_capital=1000, min_trade_value=0, rebalance_band=0)
    res = bt.run(md, tw)
    assert res.positions["AAA"].iloc[1] == 0          # nothing held at the decision close
    assert res.positions["AAA"].iloc[2] == pytest.approx(1000 / 105)  # bought at day-2 open
    assert res.equity.iloc[2] == pytest.approx(1000 / 105 * 110)
    assert res.equity.iloc[-1] == pytest.approx(1000 / 105 * 121)


def test_t212_costs():
    cm = T212CostModel()
    us = cm.cost(infer_instrument("AAPL"), 1000)
    assert us.fx == pytest.approx(1.5) and us.stamp == 0
    uk_stock_buy = cm.cost(infer_instrument("VOD.L"), 1000)
    assert uk_stock_buy.stamp == pytest.approx(5.0) and uk_stock_buy.fx == 0
    uk_stock_sell = cm.cost(infer_instrument("VOD.L"), -1000)
    assert uk_stock_sell.stamp == 0
    uk_etf = cm.cost(infer_instrument("VUSA.L"), 1000)
    assert uk_etf.stamp == 0 and uk_etf.fx == 0
    big = cm.cost(infer_instrument("VOD.L"), 20_000)
    assert big.levy == pytest.approx(1.5)


def test_costs_reduce_returns(demo_md):
    strat = REGISTRY["buy_and_hold"](rebalance="M")
    w = strat.generate_weights(demo_md)
    free = Backtester(cost_model=FlatCostModel(0)).run(demo_md, w)
    costly = Backtester(cost_model=FlatCostModel(50)).run(demo_md, w)
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]
    assert costly.costs.sum() > 0


def test_cash_never_negative_and_weights_valid(demo_md):
    for name, cls in REGISTRY.items():
        w = cls().generate_weights(demo_md)
        rows = w.dropna(how="all")
        assert (rows.fillna(0) >= -1e-12).all().all(), name
        assert (rows.fillna(0).sum(axis=1) <= 1 + 1e-9).all(), name
        res = Backtester().run(demo_md, w)
        cash = res.equity - (res.positions * demo_md.close.ffill().fillna(0)).sum(axis=1)
        assert (cash > -1e-6).all(), name
        assert res.equity.notna().all(), name


def test_signals_are_causal(demo_md):
    """Changing future prices must not change past weights."""
    for name, cls in REGISTRY.items():
        full = cls().generate_weights(demo_md)
        cut = demo_md.slice(end="2017-12-31")
        part = cls().generate_weights(cut)
        a = full.loc[:"2017-12-31"].fillna(-1)
        b = part.fillna(-1)
        pd.testing.assert_frame_equal(a, b, check_freq=False, obj=name)


def test_metrics_known_values():
    idx = pd.bdate_range("2020-01-01", periods=504)
    r = pd.Series(0.0005, index=idx)
    r.iloc[::2] = 0.0015
    m = compute_metrics(r)
    assert m["sharpe"] == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    assert m["max_drawdown"] == 0


def test_rsi_and_rebalance_mask():
    s = pd.DataFrame({"x": np.r_[np.linspace(100, 110, 20), np.linspace(110, 100, 20)]})
    r = F.rsi(s, 2)
    assert r["x"].iloc[19] > 90 and r["x"].iloc[-1] < 10
    idx = pd.bdate_range("2024-01-01", "2024-03-31")
    mask = F.rebalance_mask(idx, "M")
    assert mask.sum() == 3 and mask[pd.Timestamp("2024-02-01")] and not mask[pd.Timestamp("2024-01-31")]


def test_validation_flags_bad_data():
    idx = pd.bdate_range("2024-01-01", periods=10)
    c = np.array([10, 10, 10, 10, 10, 10, 5, 5.1, 5.2, 5.3])
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "adj_close": c, "volume": 1}, index=idx)
    checks = set(validate_bars(df, "X")["check"])
    assert {"large_move", "stale_price"} <= checks


def test_store_caches(tmp_path):
    store = DataStore(tmp_path, SyntheticProvider(end="2020-12-31"))
    a = store.get("SYN01", end="2020-12-31")
    assert any(tmp_path.joinpath("synthetic").iterdir())
    b = store.get("SYN01", end="2020-12-31")
    pd.testing.assert_frame_equal(a, b, check_freq=False)


def test_sweep_and_walkforward(demo_md):
    cls = REGISTRY["xs_momentum"]
    table = sweep(cls, demo_md, {"lookback": [63, 126], "top_n": [2, 3]})
    assert len(table) == 4 and table["sharpe"].notna().all()
    wf = walk_forward(cls, demo_md, {"lookback": [63, 126]}, train_years=3, test_years=1)
    assert len(wf.folds) >= 4
    assert wf.returns.index.is_monotonic_increasing and wf.returns.notna().all()


def test_ic_summary_runs(demo_md):
    sig = F.momentum(demo_md.close, 63, 5)
    tab = ic_summary(sig, demo_md, horizons=(5, 10))
    assert list(tab.index) == [5, 10]


def test_instrument_overrides():
    book = InstrumentBook(pd.DataFrame([{"symbol": "FOO.L", "currency": "GBP", "asset_type": "etf",
                                         "region": "UK", "t212_ticker": "FOOl_EQ", "aim": False,
                                         "price_unit": 1.0}]))
    assert book["FOO.L"].asset_type == "etf"
    assert book["BAR.L"].asset_type == "stock"


def test_dividend_adjusted_close_matches_manual():
    from quantlab.data.providers import dividend_adjusted_close
    idx = pd.bdate_range("2024-01-01", periods=5)
    close = pd.Series([100.0, 100.0, 98.0, 99.0, 99.0], index=idx)
    divs = pd.Series([2.0], index=[idx[2]])  # ex-date day 2, previous close 100
    adj = dividend_adjusted_close(close, divs)
    assert adj.iloc[:2].tolist() == pytest.approx([98.0, 98.0])  # x (1 - 2/100)
    assert adj.iloc[2:].tolist() == pytest.approx(close.iloc[2:].tolist())
    # Total return through the ex-date is flat: price fell by exactly the dividend.
    assert adj.iloc[2] / adj.iloc[1] == pytest.approx(1.0)
    # A dividend dated on a weekend applies on the next bar.
    weekend = pd.Series([2.0], index=[pd.Timestamp("2024-01-06")])
    idx2 = pd.bdate_range("2024-01-01", periods=7)
    c2 = pd.Series(100.0, index=idx2)
    adj2 = dividend_adjusted_close(c2, weekend)
    assert adj2.loc[:"2024-01-05"].eq(98.0).all() and adj2.loc["2024-01-08":].eq(100.0).all()


def test_clean_bars_drops_phantom_runs_keeps_quiet_drift():
    from quantlab.data.validate import clean_bars
    idx = pd.bdate_range("2024-01-01", periods=10)
    close = [10, 10.1, 16.4, 16.5, 10.2, 10.3, 10.2, 0, 10.4, 10.5]
    vol = [100, 100, 0, 0, 100, 100, 100, 100, 100, 100]
    df = pd.DataFrame({"open": [0, 10, 16.4, 16.5, 10.2, 10.3, 10.2, 10.3, 10.4, 10.5],
                       "high": [10, 10.2, 16.4, 16.5, 10.2, 10.3, 10.0, 10.4, 10.5, 10.6],
                       "low": [10, 10.0, 16.4, 16.5, 10.1, 10.2, 10.1, 10.2, 10.3, 10.4],
                       "close": close, "volume": vol}, index=idx, dtype=float)
    out, counts = clean_bars(df)
    assert counts["phantom_bars"] == 2 and idx[2] not in out.index and idx[3] not in out.index
    assert idx[7] not in out.index                           # non-positive close removed
    assert out.loc[idx[0], "open"] == 10                      # zero open filled from close
    assert out.loc[idx[6], "high"] == pytest.approx(10.2)    # high widened to include close
    assert ((out["high"] >= out[["open", "close"]].max(axis=1)) &
            (out["low"] <= out[["open", "close"]].min(axis=1))).all()
    # A thin line drifting >20% over a long zero-volume spell must be kept.
    idx3 = pd.bdate_range("2024-01-01", periods=40)
    c3 = np.linspace(10, 14, 40)
    v3 = np.r_[100, np.zeros(38), 100]
    thin = pd.DataFrame({"open": c3, "high": c3, "low": c3, "close": c3, "volume": v3}, index=idx3)
    out3, counts3 = clean_bars(thin)
    assert counts3["phantom_bars"] == 0 and len(out3) == 40


def test_allocators_properties():
    from quantlab.portfolio import ALLOCATORS, allocate, risk_contributions
    rng = np.random.default_rng(0)
    vol = np.array([0.10, 0.15, 0.20, 0.30, 0.25])
    corr = np.full((5, 5), 0.5); np.fill_diagonal(corr, 1.0)
    corr[0, 1] = corr[1, 0] = 0.9
    cov = corr * np.outer(vol, vol)
    for name in ALLOCATORS:
        w = allocate(name, cov)
        assert w.sum() == pytest.approx(1) and (w >= -1e-12).all(), name
    erc = allocate("risk_parity", cov)
    assert risk_contributions(erc, cov) == pytest.approx(np.full(5, 0.2), abs=1e-6)
    budget = allocate("risk_parity", cov, budgets=np.array([2, 1, 1, 1, 1]))
    assert risk_contributions(budget, cov)[0] == pytest.approx(2 / 6, abs=1e-6)
    mv = allocate("min_variance", cov)
    for name in ALLOCATORS:
        w = allocate(name, cov)
        assert mv @ cov @ mv <= w @ cov @ w + 1e-10, name
    capped = allocate("min_variance", cov, max_weight=0.3)
    assert capped.max() <= 0.3 + 1e-9 and capped.sum() == pytest.approx(1)


def test_correlation_cleaning_reduces_estimation_error():
    from quantlab.portfolio import rmt_corr, sample_corr, shrink_corr
    rng = np.random.default_rng(1)
    k, t = 20, 120                                   # few observations per asset: noisy
    true = np.full((k, k), 0.3); np.fill_diagonal(true, 1.0)
    x = rng.multivariate_normal(np.zeros(k), true, size=t)
    err = lambda c: np.linalg.norm(c - true)         # noqa: E731
    shrunk, delta = shrink_corr(x)
    denoised, n_factors = rmt_corr(x)
    assert 0 < delta <= 1 and n_factors >= 1
    assert err(shrunk) < err(sample_corr(x)) and err(denoised) < err(sample_corr(x))
    for c in (shrunk, denoised):
        assert np.allclose(np.diag(c), 1) and np.linalg.eigvalsh(c).min() > 0


def test_constructor_respects_picks_cash_and_vol_target(demo_md):
    from quantlab.portfolio import PortfolioConstructor
    raw = pd.DataFrame(np.nan, index=demo_md.dates, columns=demo_md.symbols)
    raw.iloc[300, :3] = 0.25                          # 3 picks, 25% cash
    out = PortfolioConstructor(method="hrp").apply(demo_md, raw)
    row = out.iloc[300]
    assert row.iloc[:3].gt(0).all() and row.iloc[3:].eq(0).all()
    assert row.sum() == pytest.approx(0.75)
    assert out.drop(out.index[300]).isna().all().all()
    low = PortfolioConstructor(target_vol=0.02).apply(demo_md, raw).iloc[300]
    assert low.sum() < 0.75                           # scaled down to hit 2% vol
