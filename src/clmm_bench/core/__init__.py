"""Core domain objects and Uniswap v3 math -- the stable foundation every other
layer builds on. See ``core/README.md`` for full details.

* :class:`MarketState` (``market.py``) -- immutable per-step market snapshot
  (price, volume, active liquidity) passed from data sources to the engine.
* :class:`Pool` (``pool.py``) -- static CLMM pool descriptor: fee tier + token
  labels.
* :class:`LPPosition` (``position.py``) -- a concentrated-liquidity position's
  principal: price range + liquidity (no fee state).
* :mod:`v3_math` (``v3_math.py``) -- pure Uniswap v3 math primitives the objects
  above delegate to (tick/price conversions, position amounts and value).
"""

from . import v3_math
from .market import MarketState
from .pool import Pool
from .position import LPPosition

__all__ = ["MarketState", "Pool", "LPPosition", "v3_math"]
