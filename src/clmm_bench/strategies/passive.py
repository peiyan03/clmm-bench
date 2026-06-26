"""Passive (wide, fixed-range) baseline strategy."""

from typing import Optional

from ..core.market import MarketState
from ..core.position import LPPosition
from .base import Range, Strategy


class PassiveStrategy(Strategy):
    """Open a fixed range around the initial price and never rebalance.

    The range is ``[p0 * (1 - width), p0 * (1 + width)]`` where ``p0`` is the
    first observed price. This is the wide/passive baseline.
    """

    def __init__(self, width: float = 0.5) -> None:
        if not 0 < width < 1:
            raise ValueError("width must be in (0, 1)")
        self.width = width

    def initial_range(self, state: MarketState) -> Range:
        return state.price * (1 - self.width), state.price * (1 + self.width)

    def rebalance(self, state: MarketState, position: LPPosition) -> Optional[Range]:
        return None  # passive: hold forever
