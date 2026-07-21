"""LP strategy taxonomy: the common interface plus the concrete strategy classes.

:class:`Strategy` is the abstraction every strategy implements;
:class:`PassiveStrategy` (wide, fixed) and :class:`ResetStrategy` (re-centring)
are the classes implemented so far. Further strategy classes (fixed-narrow, active, ...)
are added as sibling modules and exported here.
"""

from .base import Range, Strategy
from .passive import PassiveStrategy
from .reset import ResetStrategy

__all__ = ["Strategy", "Range", "PassiveStrategy", "ResetStrategy"]
