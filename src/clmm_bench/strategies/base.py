"""Strategy abstraction.

A ``Strategy`` decides *where* to place liquidity (the price range) and *when*
to move it. It is intentionally decoupled from position sizing and cost
accounting: it only returns ranges, and the engine turns a range into a concrete
:class:`~clmm_bench.core.position.LPPosition` (sizing liquidity from available
capital and charging transaction costs). This keeps strategies small, pure, and
easy to test, and lets new strategies plug in without touching the engine.

Concrete baselines live in sibling modules (:mod:`clmm_bench.strategies.passive`,
:mod:`clmm_bench.strategies.reset`); new strategy classes (fixed-narrow, active,
...) are added as further siblings.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple

from ..core.market import MarketState
from ..core.position import LPPosition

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
