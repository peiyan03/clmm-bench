"""The simulation system: the CLMM engine and the LP strategies it runs.

Groups :mod:`clmm_bench.system.engine` (the event-driven backtester + fee model)
and :mod:`clmm_bench.system.strategies` (the LP strategy taxonomy). These consume
the shared :mod:`clmm_bench.core` domain objects and produce the per-step histories
that :mod:`clmm_bench.analysis` measures.
"""
