"""Evaluation layer: what is searched, how it is run, and what gets reported.

The package is three layers, outermost first:

* :mod:`runner` -- the single entry point. ``run_study`` runs any set of diagnostics
  over any set of pools in one call; ``run_sweep`` repeats that across a gas ladder.
  The CLI (``experiments/run_study.py``) and the notebook workflow are both thin skins
  over it.
* :mod:`diagnostics` -- one module per reported diagnostic, each owning its artifacts in
  the output bundle. See that package's docstring for the module-to-artifact map.
* The modules re-exported below -- the shared vocabulary the diagnostics are built from:
  which pools and window (:mod:`scope`), how much capital and gas (:mod:`capital`), the
  parameter grid being searched (:mod:`grid`), how configs are run and scored
  (:mod:`comparison`, :mod:`selection`), the train/test schedule (:mod:`walk_forward`),
  and the regime labels (:mod:`regimes`).

Pure computation throughout; presentation lives in
:mod:`clmm_bench.analysis.reporting`, and the statistical primitives the diagnostics
call (CSCV, Deflated Sharpe, Spearman) live in :mod:`clmm_bench.analysis.metrics`.
"""

from .comparison import StrategyResult, compare_strategies
from .grid import (
    DEFAULT_RESET_THRESHOLD_FRACS,
    DEFAULT_RESET_WIDTHS,
    QUICK_RESET_THRESHOLD_FRACS,
    QUICK_RESET_WIDTHS,
    StrategyConfig,
    as_strategy_specs,
    default_reset_grid,
    passive_baseline_grid,
    relative_reset_grid,
)
from .regimes import RegimeLabel, RegimeWindow, classify_regimes, theil_sen_slope_ci
from .runner import ALL_DIAGNOSTICS, StudyResult, build_diagnostics_vs_gas, run_study, run_sweep
from .scope import MAIN_STUDY_POOLS, SPARSE_POOL, STUDY_END, STUDY_START
from .selection import (
    ScoredConfigResult,
    config_daily_returns,
    daily_return_matrix,
    daily_returns_from_records,
    evaluate_configs,
    select_best,
)
from .walk_forward import WalkForwardFold, make_walk_forward_folds

__all__ = [
    # Entry point
    "run_study",
    "run_sweep",
    "StudyResult",
    "build_diagnostics_vs_gas",
    "ALL_DIAGNOSTICS",
    # Scope
    "MAIN_STUDY_POOLS",
    "SPARSE_POOL",
    "STUDY_START",
    "STUDY_END",
    # Grid
    "StrategyConfig",
    "as_strategy_specs",
    "relative_reset_grid",
    "default_reset_grid",
    "passive_baseline_grid",
    "DEFAULT_RESET_WIDTHS",
    "DEFAULT_RESET_THRESHOLD_FRACS",
    "QUICK_RESET_WIDTHS",
    "QUICK_RESET_THRESHOLD_FRACS",
    # Running and scoring
    "StrategyResult",
    "compare_strategies",
    "ScoredConfigResult",
    "evaluate_configs",
    "select_best",
    "config_daily_returns",
    "daily_return_matrix",
    "daily_returns_from_records",
    # Protocol
    "WalkForwardFold",
    "make_walk_forward_folds",
    "RegimeLabel",
    "RegimeWindow",
    "classify_regimes",
    "theil_sen_slope_ci",
]
