"""Evaluation layer: cross-strategy analysis above the per-run metrics.

* :func:`compare_strategies` -- the multi-strategy comparison harness (implemented).
* :func:`classify_regimes` -- robust bull/bear/chop calendar-window labels.
* Reserved (not yet implemented): sensitivity analysis -- the bar-granularity /
  fee-eligibility check flagged for the methodology (``evaluation.sensitivity``,
  decision D-006).

Pure computation; presentation lives in :mod:`clmm_bench.reporting`.
"""

from .comparison import StrategyResult, compare_strategies
from .regimes import RegimeLabel, RegimeWindow, classify_regimes, theil_sen_slope_ci

__all__ = [
    "StrategyResult",
    "compare_strategies",
    "RegimeLabel",
    "RegimeWindow",
    "classify_regimes",
    "theil_sen_slope_ci",
]
