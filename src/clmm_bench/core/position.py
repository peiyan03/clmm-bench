"""The LPPosition domain object.

An ``LPPosition`` represents the *principal* of a concentrated-liquidity
position: its price range and liquidity. Fee bookkeeping is handled by the
engine (so fees survive rebalances that replace the position object), which is
why there is no ``accrued_fees`` field here.
"""

from dataclasses import dataclass
import math
from typing import Tuple

from . import v3_math


@dataclass
class LPPosition:
    """A single concentrated-liquidity position.

    Attributes
    ----------
    lower, upper:
        The price bounds of the range (``lower < upper``).
    liquidity:
        The position's liquidity ``L``.
    """

    lower: float
    upper: float
    liquidity: float

    def __post_init__(self) -> None:
        """Reject invalid ranges and negative liquidity."""
        if (
            not math.isfinite(self.lower)
            or not math.isfinite(self.upper)
            or self.lower <= 0
            or self.upper <= 0
            or self.lower >= self.upper
        ):
            raise ValueError("require 0 < lower < upper")
        if not math.isfinite(self.liquidity) or self.liquidity < 0:
            raise ValueError("liquidity must be non-negative")

    def is_in_range(self, price: float) -> bool:
        """Return whether the position is currently earning fees at ``price``."""
        return v3_math.in_range(price, self.lower, self.upper)

    def amounts(self, price: float) -> Tuple[float, float]:
        """Return the ``(token0, token1)`` reserves the position holds at ``price``."""
        return v3_math.position_amounts(self.liquidity, price, self.lower, self.upper)

    def value(self, price: float) -> float:
        """Return the position value in token1 units at ``price`` (excludes fees)."""
        return v3_math.position_value(self.liquidity, price, self.lower, self.upper)
