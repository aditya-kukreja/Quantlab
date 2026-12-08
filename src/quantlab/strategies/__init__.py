from .base import Strategy
from .constructed import Constructed
from .library import (BuyAndHold, CrossSectionalMomentum, RSI2MeanReversion, ShortTermReversal,
                      TrendVolTarget)

REGISTRY: dict[str, type[Strategy]] = {
    cls.name: cls
    for cls in (BuyAndHold, CrossSectionalMomentum, RSI2MeanReversion, TrendVolTarget, ShortTermReversal,
                Constructed)
}


def get_strategy(name: str) -> type[Strategy]:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown strategy {name!r}. Available: {sorted(REGISTRY)}") from None


__all__ = ["Strategy", "BuyAndHold", "CrossSectionalMomentum", "RSI2MeanReversion",
           "TrendVolTarget", "ShortTermReversal", "Constructed", "REGISTRY", "get_strategy"]
