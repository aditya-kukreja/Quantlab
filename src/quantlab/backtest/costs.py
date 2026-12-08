"""Trading cost models."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..data.instruments import Instrument


@dataclass
class TradeCost:
    fx: float = 0.0
    stamp: float = 0.0
    levy: float = 0.0
    slippage: float = 0.0

    @property
    def total(self) -> float:
        return self.fx + self.stamp + self.levy + self.slippage


@dataclass
class T212CostModel:
    """Trading 212 Invest / Stocks ISA costs.

    - No commission.
    - FX fee (0.15%) on every buy and sell in a currency other than the account currency.
    - UK Stamp Duty Reserve Tax (0.5%) on purchases of LSE shares; ETFs and AIM shares exempt.
    - PTM levy (GBP 1.50) on UK share trades above GBP 10,000.
    - Slippage = half the bid-ask spread plus market movement while the order fills.
    """

    account_currency: str = "GBP"
    fx_fee: float = 0.0015
    uk_stamp_duty: float = 0.005
    ptm_levy: float = 1.50
    ptm_threshold: float = 10_000.0
    slippage_bps: dict[str, float] = field(default_factory=lambda: {
        "US_etf": 2.0, "US_stock": 5.0, "UK_etf": 8.0, "UK_stock": 10.0, "other": 15.0})

    @classmethod
    def from_settings(cls, settings) -> "T212CostModel":
        c = settings.costs
        return cls(
            account_currency=settings.general["account_currency"],
            fx_fee=c["fx_fee"], uk_stamp_duty=c["uk_stamp_duty"],
            ptm_levy=c["ptm_levy"], ptm_threshold=c["ptm_threshold"],
            slippage_bps={"US_etf": c["slippage_bps_us_etf"], "US_stock": c["slippage_bps_us_stock"],
                          "UK_etf": c["slippage_bps_uk_etf"], "UK_stock": c["slippage_bps_uk_stock"],
                          "other": c["slippage_bps_other"]})

    def slippage_rate(self, inst: Instrument) -> float:
        key = f"{inst.region}_{inst.asset_type}"
        return self.slippage_bps.get(key, self.slippage_bps["other"]) / 10_000

    def cost(self, inst: Instrument, notional: float) -> TradeCost:
        """notional: signed trade value (+ buy, - sell) in the instrument's price currency."""
        size = abs(notional)
        tc = TradeCost(slippage=size * self.slippage_rate(inst))
        if inst.currency != self.account_currency:
            tc.fx = size * self.fx_fee
        if inst.is_uk_stock:
            if notional > 0 and not inst.aim:
                tc.stamp = size * self.uk_stamp_duty
            if size > self.ptm_threshold:
                tc.levy = self.ptm_levy
        return tc


@dataclass
class FlatCostModel:
    """Simple proportional cost, handy for sensitivity tests (e.g. 'does it survive 20 bps?')."""

    bps: float = 10.0

    def cost(self, inst: Instrument, notional: float) -> TradeCost:
        return TradeCost(slippage=abs(notional) * self.bps / 10_000)
