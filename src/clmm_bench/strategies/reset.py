"""Reset (re-centring) baseline strategy."""

from typing import Optional

from ..core.market import MarketState
from ..core.position import LPPosition
from .base import Range, Strategy


class ResetStrategy(Strategy):
    """Re-centre a fixed-width range whenever the price leaves it.

    A simple reset (active) baseline: keeps a band of half-width ``width`` around
    the price. When the price exits the current range, it requests a new range
    re-centred on the current price. Exercises the engine's rebalance path.
    """

    def __init__(self, width: float = 0.1) -> None:
        if not 0 < width < 1:
            raise ValueError("width must be in (0, 1)")
        self.width = width

    def _band(self, price: float) -> Range:
        return price * (1 - self.width), price * (1 + self.width)

    def initial_range(self, state: MarketState) -> Range:
        return self._band(state.price)

    def rebalance(self, state: MarketState, position: LPPosition) -> Optional[Range]:
        if position.is_in_range(state.price):
            return None
        return self._band(state.price)
