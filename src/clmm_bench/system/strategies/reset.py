"""Reset strategy: re-centre a fixed-width range when price exits it or drifts past
a threshold from the range centre."""

import math
from typing import Optional

from ...core.market import MarketState
from ...core.position import LPPosition
from .base import Range, Strategy


class ResetStrategy(Strategy):
    """Re-centre a fixed-width range on exit or center drift.

    A simple active strategy: keeps a **ratio-symmetric** band
    ``[p / (1 + width), p * (1 + width)]`` around the price (symmetric in Uniswap
    v3 tick space; ~linear ``±width`` for small ``width``). By default it
    rebalances only when price exits the range. A ``rebalance_threshold`` can
    trigger earlier re-centering when price moves far enough from the range center.
    """

    def __init__(self, width: float = 0.1, rebalance_threshold: Optional[float] = None) -> None:
        if not 0 < width < 1:
            raise ValueError("width must be in (0, 1)")
        if rebalance_threshold is not None and rebalance_threshold <= 0:
            raise ValueError("rebalance_threshold must be positive or None")
        self.width = width
        self.rebalance_threshold = rebalance_threshold

    def _band(self, price: float) -> Range:
        return price / (1 + self.width), price * (1 + self.width)

    def initial_range(self, state: MarketState) -> Range:
        return self._band(state.price)

    def rebalance(self, state: MarketState, position: LPPosition) -> Optional[Range]:
        if position.is_in_range(state.price) and not self._threshold_crossed(state.price, position):
            return None
        return self._band(state.price)

    def _threshold_crossed(self, price: float, position: LPPosition) -> bool:
        # Reference the *actual* deployed range's centre, not a stored value, so a
        # rebalance that the engine declines to execute (e.g. uneconomic under gas)
        # can never desync the strategy from the position it is holding. The centre
        # of a ratio-symmetric band is the geometric mean of its bounds (= the price
        # the band was built at), not the arithmetic mean.
        if self.rebalance_threshold is None:
            return False
        center = math.sqrt(position.lower * position.upper)
        return abs(price / center - 1) >= self.rebalance_threshold
