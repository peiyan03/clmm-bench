"""Core domain objects and Uniswap v3 math.

The stable foundation of CLMM-Bench: the immutable :class:`MarketState` that
flows through the simulation, the :class:`Pool` descriptor, the
:class:`LPPosition` principal object, and the :mod:`v3_math` primitives they all
build on. Everything else in the framework depends on this layer.
"""

from . import v3_math
from .market import MarketState
from .pool import Pool
from .position import LPPosition

__all__ = ["MarketState", "Pool", "LPPosition", "v3_math"]
