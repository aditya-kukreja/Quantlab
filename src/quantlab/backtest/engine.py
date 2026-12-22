"""Daily portfolio backtester.

Timeline for every trading day t:
  1. At the close of t the strategy decides target weights using data up to t.
  2. Orders execute at the open of t+1 (fill="next_open") or close of t+1 ("next_close").
  3. Costs are charged in cash; the portfolio is marked to market at each close.

Target weights: a DataFrame (dates x symbols). A row with any value is a rebalance
instruction (missing symbols = 0). An all-NaN row means "no instruction, hold".
Weights are fractions of equity; their sum should be <= 1 (long-only, unlevered).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.market import MarketData
from .costs import T212CostModel
from .metrics import compute_metrics


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    positions: pd.DataFrame        # shares held at each close
    weights: pd.DataFrame          # end-of-day weights
    trades: pd.DataFrame
    costs: pd.Series               # daily total costs
    turnover: pd.Series            # daily one-way turnover as fraction of equity
    target_weights: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def metrics(self, benchmark: pd.Series | None = None, n_trials: int = 1) -> dict:
        return compute_metrics(self.returns, benchmark=benchmark, turnover=self.turnover,
                               costs=self.costs, equity=self.equity, weights=self.weights,
                               trades=self.trades, n_trials=n_trials)

    def summary(self, benchmark: pd.Series | None = None, n_trials: int = 1) -> pd.Series:
        from .metrics import format_metrics
        return format_metrics(self.metrics(benchmark, n_trials))


class Backtester:
    def __init__(self, cost_model=None, initial_capital: float = 10_000.0, fill: str = "next_open",
                 fractional_shares: bool = True, min_trade_value: float = 25.0,
                 rebalance_band: float = 0.02, max_gross: float = 1.0):
        if fill not in ("next_open", "next_close"):
            raise ValueError("fill must be 'next_open' or 'next_close'")
        self.cost_model = cost_model or T212CostModel()
        self.initial_capital = float(initial_capital)
        self.fill = fill
        self.fractional = fractional_shares
        self.min_trade_value = min_trade_value
        self.band = rebalance_band
        self.max_gross = max_gross

    @classmethod
    def from_settings(cls, settings, **overrides) -> "Backtester":
        b = {**settings.backtest, **overrides}
        cost_model = overrides.pop("cost_model", None) or T212CostModel.from_settings(settings)
        return cls(cost_model=cost_model, initial_capital=b["initial_capital"], fill=b["fill"],
                   fractional_shares=b["fractional_shares"], min_trade_value=b["min_trade_value"],
                   rebalance_band=b["rebalance_band"])

    def run(self, md: MarketData, target_weights: pd.DataFrame, start=None, end=None) -> BacktestResult:
        tw = target_weights.reindex(columns=md.symbols)
        if start is not None or end is not None:
            md = md.slice(start, end)
        dates = md.dates
        # Carry in the latest instruction made before the window, so a window that
        # starts between rebalance dates is invested from its first session.
        before = tw[tw.index < dates[0]]
        before = before[before.notna().any(axis=1)]
        seed = before.iloc[-1].to_numpy(float) if len(before) else None
        tw = tw.reindex(dates)  # rows outside the window are dropped
        syms = md.symbols
        n, k = len(dates), len(syms)
        insts = [md.instruments[s] for s in syms]

        opens = md.open.to_numpy(float)
        closes = md.close.to_numpy(float)
        exec_px_all = opens if self.fill == "next_open" else closes
        W = tw.to_numpy(float)
        has_row = ~np.isnan(W).all(axis=1)

        gross = np.nansum(np.abs(W), axis=1)
        if np.any(gross[has_row] > self.max_gross + 1e-9):
            scale = np.where(gross > self.max_gross, self.max_gross / np.maximum(gross, 1e-12), 1.0)
            W = W * scale[:, None]

        shares = np.zeros(k)
        cash = self.initial_capital
        last_px = np.full(k, np.nan)

        eq = np.empty(n)
        pos_hist = np.zeros((n, k))
        wt_hist = np.zeros((n, k))
        cost_hist = np.zeros(n)
        turn_hist = np.zeros(n)
        trades: list[dict] = []
        pending: np.ndarray | None = seed

        for i in range(n):
            px = exec_px_all[i]
            if pending is not None:
                tradable = ~np.isnan(px)
                val_px = np.where(tradable, px, last_px)
                val_px_safe = np.nan_to_num(val_px)
                holdings_val = shares * val_px_safe
                equity_now = cash + holdings_val.sum()
                cur_w = holdings_val / equity_now if equity_now > 0 else np.zeros(k)
                target = np.nan_to_num(pending)
                # Symbols that cannot trade today keep their current weight.
                target = np.where(tradable, target, cur_w)
                delta_w = target - cur_w
                trade_val = delta_w * equity_now
                # The band only damps re-sizing of positions already held; new entries and full
                # exits always go through (entries still need min_trade_value).
                full_exit = (target == 0) & (shares != 0)
                resize = (shares != 0) & (target != 0)
                skip = ((resize & (np.abs(delta_w) < self.band))
                        | (np.abs(trade_val) < self.min_trade_value)) & ~full_exit
                trade_val = np.where(skip | ~tradable, 0.0, trade_val)
                dq = np.divide(trade_val, px, out=np.zeros(k), where=tradable & (px > 0))
                if not self.fractional:
                    dq = np.trunc(dq)
                dq = np.where(full_exit & tradable, -shares, dq)  # exit exactly

                day_cost = 0.0
                day_turn = 0.0
                # Sells first to free cash, then buys (scaled down if cash runs short).
                for phase in ("sell", "buy"):
                    idx = np.where(dq < 0)[0] if phase == "sell" else np.where(dq > 0)[0]
                    if phase == "buy" and len(idx):
                        need = sum(dq[j] * px[j] + self.cost_model.cost(insts[j], dq[j] * px[j]).total
                                   for j in idx)
                        if need > cash > 0:
                            dq[idx] *= max(cash, 0.0) / need
                        elif cash <= 0:
                            dq[idx] = 0.0
                    for j in idx:
                        if dq[j] == 0:
                            continue
                        notional = dq[j] * px[j]
                        tc = self.cost_model.cost(insts[j], notional)
                        cash -= notional + tc.total
                        shares[j] += dq[j]
                        if abs(shares[j]) < 1e-10:
                            shares[j] = 0.0
                        day_cost += tc.total
                        day_turn += abs(notional)
                        trades.append({"date": dates[i], "symbol": syms[j], "side": "BUY" if dq[j] > 0 else "SELL",
                                       "shares": dq[j], "price": px[j], "notional": notional,
                                       "fx_fee": tc.fx, "stamp_duty": tc.stamp, "levy": tc.levy,
                                       "slippage": tc.slippage, "cost": tc.total})
                cost_hist[i] = day_cost
                turn_hist[i] = day_turn / equity_now if equity_now > 0 else 0.0
                pending = None

            c = closes[i]
            last_px = np.where(~np.isnan(c), c, last_px)
            mv = shares * np.nan_to_num(last_px)
            eq[i] = cash + mv.sum()
            pos_hist[i] = shares
            wt_hist[i] = mv / eq[i] if eq[i] > 0 else 0.0

            if has_row[i]:
                pending = W[i]  # decided at today's close, executed next session

        equity = pd.Series(eq, index=dates, name="equity")
        rets = equity.pct_change().fillna(0.0).rename("returns")
        trades_df = pd.DataFrame(trades, columns=["date", "symbol", "side", "shares", "price", "notional",
                                                  "fx_fee", "stamp_duty", "levy", "slippage", "cost"])
        return BacktestResult(
            equity=equity, returns=rets,
            positions=pd.DataFrame(pos_hist, index=dates, columns=syms),
            weights=pd.DataFrame(wt_hist, index=dates, columns=syms),
            trades=trades_df,
            costs=pd.Series(cost_hist, index=dates, name="costs"),
            turnover=pd.Series(turn_hist, index=dates, name="turnover"),
            target_weights=tw,
            meta={"fill": self.fill, "initial_capital": self.initial_capital,
                  "cost_model": type(self.cost_model).__name__},
        )
