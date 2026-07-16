"""LP strategy taxonomy: the common interface plus baseline strategies.

:class:`Strategy` is the abstraction every strategy implements;
:class:`PassiveStrategy` (wide, fixed) and :class:`ResetStrategy` (re-centring)
are the current baselines. Further strategy classes (fixed-narrow, active, ...)
are added as sibling modules and exported here.
"""

from .base import Range, Strategy
from .passive import PassiveStrategy
from .reset import ResetStrategy

__all__ = ["Strategy", "Range", "PassiveStrategy", "ResetStrategy"]
