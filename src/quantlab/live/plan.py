"""Dry-run rebalance planner: what would the strategy trade at the next session?

This is the bridge between backtest and live trading. It runs the strategy's own
`generate_weights()` on data up to the latest close, compares the latest target with what
you hold, and applies the same rules as the backtest engine (rebalance band, minimum trade
size, full exits). It never sends an order.

Only symbols in the strategy's universe are managed. Anything else you hold is reported as
"not managed" and left alone, so the planner can run against a whole Trading 212 account.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..backtest.costs import T212CostModel
from ..data.instruments import InstrumentBook
from ..data.market import MarketData

ORDER_COLUMNS = ["symbol", "t212_ticker", "side", "current_weight", "target_weight", "trade_value",
                 "est_quantity", "est_price", "est_cost", "reason"]


@dataclass
class Plan:
    decision_date: pd.Timestamp       # close the targets were decided on
    data_date: pd.Timestamp           # latest bar in the data
    rebalance_due: bool               # the strategy issued an instruction on data_date
    capital: float                    # sleeve value used for sizing (account currency)
    cash: float
    targets: pd.Series                # symbol -> target weight
    orders: pd.DataFrame              # one row per order
    unmanaged: pd.DataFrame           # holdings outside the universe, left alone
    warnings: list[str] = field(default_factory=list)

    def summary(self, show_orders: bool | None = None) -> str:
        """Readable report. Orders are hidden on days with no rebalance unless show_orders=True."""
        show_orders = self.rebalance_due if show_orders is None else show_orders
        lines = [f"Data up to {self.data_date.date()}; targets decided at the close of "
                 f"{self.decision_date.date()}.",
                 f"Sleeve value {self.capital:,.2f} (cash {self.cash:,.2f})."]
        if not self.rebalance_due:
            lines.append("No rebalance is due: the strategy keeps its last targets until its next "
                         "rebalance day." + ("" if show_orders else
                                             " Use --force to see the orders that would reach them now."))
        lines += [f"WARNING: {w}" for w in self.warnings]
        if not show_orders:
            pass
        elif self.orders.empty:
            lines.append("No orders: holdings already match the targets within the rebalance band.")
        else:
            show = self.orders.copy()
            for c in ("current_weight", "target_weight"):
                show[c] = (show[c] * 100).map("{:.1f}%".format)
            for c in ("trade_value", "est_cost", "est_price"):
                show[c] = show[c].map("{:,.2f}".format)
            show["est_quantity"] = show["est_quantity"].map("{:,.4f}".format)
            lines.append(show.to_string(index=False))
            lines.append(f"Estimated costs: {self.orders['est_cost'].sum():,.2f}")
        if not self.unmanaged.empty:
            lines.append(f"Not managed (left alone): {', '.join(map(str, self.unmanaged['t212_ticker']))}")
        return "\n".join(lines)


def latest_targets(weights: pd.DataFrame) -> tuple[pd.Timestamp, pd.Series, bool]:
    """(decision date, target weights, whether the last row itself is an instruction)."""
    rows = weights.dropna(how="all")
    if rows.empty:
        raise ValueError("The strategy has not issued any targets yet (not enough history?)")
    last_date = rows.index[-1]
    return last_date, rows.iloc[-1].fillna(0.0), last_date == weights.index[-1]


def holdings_to_symbols(positions: pd.DataFrame, book: InstrumentBook, symbols: list[str]
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map Trading 212 positions onto universe symbols. Returns (managed, unmanaged)."""
    t212_to_symbol = {book[s].t212_ticker: s for s in symbols if book[s].t212_ticker}
    pos = positions.copy()
    pos["symbol"] = pos["t212_ticker"].map(t212_to_symbol)
    return pos[pos["symbol"].notna()], pos[pos["symbol"].isna()]


def plan_rebalance(md: MarketData, weights: pd.DataFrame, holdings: pd.DataFrame | None = None,
                   cash: float = 0.0, capital: float | None = None, cost_model=None,
                   rebalance_band: float = 0.02, min_trade_value: float = 25.0,
                   fractional_shares: bool = True, stale_days: int = 4,
                   today: pd.Timestamp | None = None) -> Plan:
    """Build the order list for the next session.

    md: market data in the ACCOUNT currency (load with base_currency="GBP"), so latest closes
        price the orders.
    holdings: columns symbol, quantity, and optionally value (account currency) and t212_ticker.
        Rows without a symbol are treated as unmanaged.
    cash: cash available to this strategy. capital: optional cap on the sleeve size.
    """
    cost_model = cost_model or T212CostModel()
    warnings: list[str] = []
    decision, target, due = latest_targets(weights.reindex(columns=md.symbols))
    data_date = md.dates[-1]
    today = (today or pd.Timestamp.today()).normalize()
    if np.busday_count(data_date.date(), today.date()) > stale_days:
        warnings.append(f"latest bar is {data_date.date()}; refresh data before trading")

    prices = md.close.ffill().iloc[-1]
    holdings = holdings if holdings is not None else pd.DataFrame(columns=["symbol", "quantity"])
    if "symbol" not in holdings:
        holdings = holdings.assign(symbol=np.nan)
    unmanaged = holdings[holdings["symbol"].isna() | ~holdings["symbol"].isin(md.symbols)]
    managed = holdings.drop(unmanaged.index).groupby("symbol")["quantity"].sum()
    managed = managed.reindex(md.symbols).fillna(0.0)

    value = managed * prices.fillna(0.0)
    if "value" in holdings and holdings["value"].notna().any():
        # Prefer the broker's own valuation of what is held (it includes today's FX).
        broker_val = holdings.drop(unmanaged.index).groupby("symbol")["value"].sum()
        value = broker_val.reindex(md.symbols).fillna(value)
    sleeve = float(value.sum() + cash)
    if capital is not None:
        if capital < value.sum():
            warnings.append(f"capital {capital:,.2f} is below the value already held "
                            f"({value.sum():,.2f}); sizing to the holdings instead")
        sleeve = max(float(capital), float(value.sum()))
        if sleeve - value.sum() > cash + 1e-9:
            warnings.append(f"buys assume {sleeve - value.sum():,.2f} of cash but only "
                            f"{cash:,.2f} is available")
    if sleeve <= 0:
        raise ValueError("Nothing to allocate: no holdings, no cash and no --capital")

    cur_w = value / sleeve
    rows = []
    for sym in md.symbols:
        tgt, cur = float(target.get(sym, 0.0)), float(cur_w.get(sym, 0.0))
        px = prices.get(sym)
        dw = tgt - cur
        trade_val = dw * sleeve
        held = managed[sym] != 0
        if abs(trade_val) < 1e-9:
            continue
        full_exit = tgt == 0 and held
        if not full_exit:
            if held and tgt > 0 and abs(dw) < rebalance_band:
                continue
            if abs(trade_val) < min_trade_value:
                continue
        if px is None or not np.isfinite(px) or px <= 0:
            warnings.append(f"no price for {sym}; skipped")
            continue
        qty = -managed[sym] if full_exit else trade_val / px
        if not fractional_shares:
            qty = float(np.trunc(qty))
        inst = md.instruments[sym]
        rows.append({
            "symbol": sym, "t212_ticker": inst.t212_ticker, "side": "BUY" if qty > 0 else "SELL",
            "current_weight": cur, "target_weight": tgt, "trade_value": qty * px,
            "est_quantity": qty, "est_price": px,
            "est_cost": cost_model.cost(inst, qty * px).total,
            "reason": "exit" if full_exit else ("entry" if not held else "resize"),
        })
    orders = pd.DataFrame(rows, columns=ORDER_COLUMNS)
    if not orders.empty:  # sells first, as the engine does, so buys can use the proceeds
        orders = orders.sort_values(["side", "trade_value"], ascending=[False, True], ignore_index=True)
    buys = orders.loc[orders["side"] == "BUY", "trade_value"].sum()
    sells = -orders.loc[orders["side"] == "SELL", "trade_value"].sum()
    if buys > cash + sells + 1e-6:
        warnings.append(f"buys ({buys:,.2f}) exceed cash plus sale proceeds ({cash + sells:,.2f})")
    return Plan(decision, data_date, due, sleeve, cash, target[target > 0], orders,
                unmanaged.reset_index(drop=True), warnings)
