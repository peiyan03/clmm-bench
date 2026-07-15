"""Reset (re-centring) baseline strategy."""

from typing import Optional

from ..core.market import MarketState
from ..core.position import LPPosition
from .base import Range, Strategy


class ResetStrategy(Strategy):
    """Re-centre a fixed-width range on exit or center drift.

    A simple reset (active) baseline: keeps a band of half-width ``width`` around
    the price. By default it rebalances only when price exits the range. A
    ``rebalance_threshold`` can trigger earlier re-centering when price moves far
    enough from the active range center.
    """

    def __init__(self, width: float = 0.1, rebalance_threshold: Optional[float] = None) -> None:
        if not 0 < width < 1:
            raise ValueError("width must be in (0, 1)")
        if rebalance_threshold is not None and rebalance_threshold <= 0:
            raise ValueError("rebalance_threshold must be positive or None")
        self.width = width
        self.rebalance_threshold = rebalance_threshold
        self._center: Optional[float] = None

    def _band(self, price: float) -> Range:
        return price * (1 - self.width), price * (1 + self.width)

    def initial_range(self, state: MarketState) -> Range:
        self._center = state.price
        return self._band(state.price)

    def rebalance(self, state: MarketState, position: LPPosition) -> Optional[Range]:
        if position.is_in_range(state.price) and not self._threshold_crossed(state.price):
            return None
        self._center = state.price
        return self._band(state.price)

    def _threshold_crossed(self, price: float) -> bool:
        if self.rebalance_threshold is None:
            return False
        center = self._center
        if center is None:
            return False
        return abs(price / center - 1) >= self.rebalance_threshold
