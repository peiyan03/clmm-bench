"""Simulation engine and fee model.

:class:`SimulationEngine` runs one strategy over one data source and emits a list
of :class:`StepRecord` rows for the metrics layer. :func:`accrue_fee` (in
:mod:`clmm_bench.system.engine.fees`) is the isolated fee-attribution model.
"""

from .engine import SimulationEngine, StepRecord
from .fees import accrue_fee

__all__ = ["SimulationEngine", "StepRecord", "accrue_fee"]
