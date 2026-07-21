"""Evaluation layer: cross-strategy analysis above the per-run metrics.

* :func:`compare_strategies` -- the multi-strategy comparison harness (implemented).
* :func:`reset_strategy_grid` -- reset-strategy parameter grids for optimisation.
* :func:`walk_forward_select` -- in-sample selection and out-of-sample evaluation.
* :func:`classify_regimes` -- robust bull/bear/chop calendar-window labels.
* Reserved (not yet implemented): sensitivity analysis -- the bar-granularity /
  fee-eligibility check flagged for the methodology (``evaluation.sensitivity``).

Pure computation; presentation lives in :mod:`clmm_bench.analysis.reporting`.
"""

from .comparison import StrategyResult, compare_strategies
from .cscv import PBOResult, market_neutral, pbo
from .grid import (
    DEFAULT_RESET_THRESHOLD_FRACS,
    DEFAULT_RESET_WIDTHS,
    QUICK_RESET_THRESHOLD_FRACS,
    QUICK_RESET_WIDTHS,
    StrategyConfig,
    as_strategy_specs,
    default_reset_grid,
    relative_reset_grid,
    reset_strategy_grid,
)
from .regimes import RegimeLabel, RegimeWindow, classify_regimes, theil_sen_slope_ci
from .selection import (
    ScoredConfigResult,
    config_daily_returns,
    daily_return_matrix,
    daily_returns_from_records,
    evaluate_configs,
    select_best,
)
from .study import MAIN_STUDY_POOLS, SPARSE_POOL, STUDY_END, STUDY_START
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
    "PBOResult",
    "pbo",
    "market_neutral",
    "StrategyConfig",
    "as_strategy_specs",
    "reset_strategy_grid",
    "relative_reset_grid",
    "default_reset_grid",
    "DEFAULT_RESET_WIDTHS",
    "DEFAULT_RESET_THRESHOLD_FRACS",
    "QUICK_RESET_WIDTHS",
    "QUICK_RESET_THRESHOLD_FRACS",
    "ScoredConfigResult",
    "evaluate_configs",
    "select_best",
    "config_daily_returns",
    "daily_return_matrix",
    "daily_returns_from_records",
    "MAIN_STUDY_POOLS",
    "SPARSE_POOL",
    "STUDY_START",
    "STUDY_END",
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
