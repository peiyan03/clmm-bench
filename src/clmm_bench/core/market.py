"""
The MarketState: the single data record that flows through the simulation.

``MarketState`` is deliberately *minimal*. It is the contract between data
sources and everything downstream, so it carries only what the engine currently
needs. Extra fields (e.g. realised volatility, gas price) can be added as the
data "spike" clarifies what is actually obtainable, without reshaping the engine.
"""

from dataclasses import dataclass
import math
from typing import Optional


@dataclass(frozen=True)
class MarketState:
    """An immutable snapshot of the market at one simulation step.

    Attributes
    ----------
    timestamp:
        Step index or epoch time. Used only for ordering and labelling.
    price:
        Current price of token0 in token1 (see ``v3_math`` price convention).
    volume:
        Trading volume in token1 units over the step just elapsed. Drives fee
        accrual.
    active_liquidity:
        Total liquidity active at the current price (optional). When available
        it lets the fee model account for liquidity competition; when ``None``
        the fee model falls back to a simpler assumption (see ``engine``).
    high, low:
        The bar's high and low price (optional). When both are present the fee
        model credits the *fraction* of the bar the price spent in range, rather
        than an all-or-nothing check on ``price``; when either is ``None`` it
        falls back to that close-only check. ``price`` is the bar close.
    """

    timestamp: float
    price: float
    volume: float = 0.0
    active_liquidity: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None

    def __post_init__(self) -> None:
        """Reject market states that would make valuation or fees invalid."""
        if not math.isfinite(self.price) or self.price <= 0:
            raise ValueError("price must be positive")
        if not math.isfinite(self.volume) or self.volume < 0:
            raise ValueError("volume must be non-negative")
        if self.active_liquidity is not None and (
            not math.isfinite(self.active_liquidity) or self.active_liquidity < 0
        ):
            raise ValueError("active_liquidity must be non-negative")
        for bound in (self.high, self.low):
            if bound is not None and (not math.isfinite(bound) or bound <= 0):
                raise ValueError("high/low must be positive")
        if self.high is not None and self.low is not None and self.high < self.low:
            raise ValueError("high must be >= low")
