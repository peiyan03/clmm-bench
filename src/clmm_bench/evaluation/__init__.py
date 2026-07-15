"""Evaluation layer: cross-strategy analysis above the per-run metrics.

* :func:`compare_strategies` -- the multi-strategy comparison harness (implemented).
* :func:`reset_strategy_grid` -- reset-strategy parameter grids for optimisation.
* :func:`walk_forward_select` -- in-sample selection and out-of-sample evaluation.
* :func:`classify_regimes` -- robust bull/bear/chop calendar-window labels.
* Reserved (not yet implemented): sensitivity analysis -- the bar-granularity /
  fee-eligibility check flagged for the methodology (``evaluation.sensitivity``,
  decision D-006).

Pure computation; presentation lives in :mod:`clmm_bench.reporting`.
"""

from .comparison import StrategyResult, compare_strategies
from .grid import StrategyConfig, as_strategy_specs, reset_strategy_grid
from .regimes import RegimeLabel, RegimeWindow, classify_regimes, theil_sen_slope_ci
from .selection import ScoredConfigResult, evaluate_configs, select_best
from .walk_forward import (
    WalkForwardFold,
    WalkForwardResult,
    make_walk_forward_folds,
    snap_to_month_start,
    walk_forward_select,
)

__all__ = [
    "StrategyResult",
    "compare_strategies",
    "StrategyConfig",
    "as_strategy_specs",
    "reset_strategy_grid",
    "ScoredConfigResult",
    "evaluate_configs",
    "select_best",
    "WalkForwardFold",
    "WalkForwardResult",
    "make_walk_forward_folds",
    "snap_to_month_start",
    "walk_forward_select",
    "RegimeLabel",
    "RegimeWindow",
    "classify_regimes",
    "theil_sen_slope_ci",
]
