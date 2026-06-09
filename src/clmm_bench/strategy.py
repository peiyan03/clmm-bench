"""Strategy abstraction.

A ``Strategy`` decides *where* to place liquidity (the price range) and *when*
to move it. It is intentionally decoupled from position sizing and cost
accounting: it only returns ranges, and the engine turns a range into a concrete
:class:`~clmm_bench.position.LPPosition` (sizing liquidity from available capital
and charging transaction costs). This keeps strategies small, pure, and easy to
test, and lets new strategies plug in without touching the engine.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple

from .market import MarketState
from .position import LPPosition

# A price range, ``(lower, upper)``.
Range = Tuple[float, float]


class Strategy(ABC):
    """Abstract base class for all LP strategies.

    Subclasses implement two decisions:

    * :meth:`initial_range` -- the range to open at the first market state.
    * :meth:`rebalance` -- given the latest state and current position, either a
      new range to move into, or ``None`` to hold.
    """

    @abstractmethod
    def initial_range(self, state: MarketState) -> Range:
        """Return the ``(lower, upper)`` range for the opening position."""

    @abstractmethod
    def rebalance(self, state: MarketState, position: LPPosition) -> Optional[Range]:
        """Return a new ``(lower, upper)`` range to rebalance into, or ``None``.

        Returning ``None`` means "hold" -- no rebalance happens this step.
        """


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
