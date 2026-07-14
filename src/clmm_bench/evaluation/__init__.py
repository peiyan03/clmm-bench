"""Evaluation layer: cross-strategy analysis above the per-run metrics.

* :func:`compare_strategies` -- the multi-strategy comparison harness (implemented).
* Reserved (not yet implemented): market-regime segmentation
  (``evaluation.regimes``) and sensitivity analysis -- the bar-granularity /
  fee-eligibility check flagged for the methodology (``evaluation.sensitivity``,
  decision D-006).

Pure computation; presentation lives in :mod:`clmm_bench.reporting`.
"""

from .comparison import StrategyResult, compare_strategies

__all__ = ["StrategyResult", "compare_strategies"]
