"""One module per reported diagnostic.

Each module turns the shared machinery in the parent package (the grid, the selection
helpers, the walk-forward folds, the regime classifier) into a result for a named pool,
and each owns its artifacts in the output bundle:

* :mod:`pool_evaluation` -- full-sample grid plus walk-forward out-of-sample folds;
  writes ``cross_pool_summary.csv`` and the ``fold_*.csv`` tables.
* :mod:`ranking` -- Spearman train/test rank stability across those folds;
  writes ``ranking_stability.csv``.
* :mod:`pbo` -- Probability of Backtest Overfitting via CSCV; writes ``pbo.csv``.
* :mod:`dsr` -- Deflated Sharpe Ratio of the grid's max-Sharpe winner; writes
  ``dsr.csv``.
* :mod:`regime` -- regime-conditioned optimal width and Predictable Loss; writes
  ``regime_pl.csv`` and ``regime_summary.csv``.
* :mod:`passive_baselines` -- a never-rebalanced position held at each grid width, as a
  cross-family reference for the searched grid; writes ``passive_baselines.csv`` and
  ``passive_baselines.md``. Distinct from the *fixed reference* of :mod:`pool_evaluation`,
  which is an untuned member of the searched reset grid.

These names are the selectable keys in
:data:`clmm_bench.analysis.evaluation.runner.ALL_DIAGNOSTICS`. Nothing here is an entry
point -- to run any combination of them in one call, use
:func:`clmm_bench.analysis.evaluation.runner.run_study`.
"""

from .passive_baselines import PoolPassiveBaselines, run_pool_passive_baselines
from .dsr import PoolDSR, run_pool_dsr
from .pbo import PoolPBO, run_pool_pbo
from .pool_evaluation import (
    FoldGridResult,
    FoldSummary,
    PoolEvaluationSummary,
    build_grid,
    run_pool_evaluation,
)
from .ranking import (
    PoolRankingSummary,
    RankingStabilityRow,
    compute_ranking_stability,
    summarize_by_pool,
)
from .regime import WindowRow, analyse_pool, pool_significance, summarise

__all__ = [
    "PoolPassiveBaselines",
    "run_pool_passive_baselines",
    "PoolEvaluationSummary",
    "FoldSummary",
    "FoldGridResult",
    "build_grid",
    "run_pool_evaluation",
    "RankingStabilityRow",
    "PoolRankingSummary",
    "compute_ranking_stability",
    "summarize_by_pool",
    "PoolPBO",
    "run_pool_pbo",
    "PoolDSR",
    "run_pool_dsr",
    "WindowRow",
    "analyse_pool",
    "summarise",
    "pool_significance",
]
