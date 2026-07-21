"""Performance metrics computed from the simulation history.

All metrics are pure functions of the :class:`~clmm_bench.system.engine.StepRecord`
list produced by the engine, so adding a new metric never requires touching the
simulation. Monetary values are in token1 units. Implementation lives in
submodules; this package re-exports the public surface.

Metrics fall into four groups:

* return / PnL (:mod:`~clmm_bench.analysis.metrics.returns`,
  :mod:`~clmm_bench.analysis.metrics.decomposition`) -- :func:`total_return`,
  :func:`fee_income`, :func:`pnl_decomposition`;
* impermanent loss (:mod:`~clmm_bench.analysis.metrics.il`) -- :func:`impermanent_loss`;
* capital efficiency + activity (:mod:`~clmm_bench.analysis.metrics.activity`) --
  :func:`capital_efficiency`, :func:`time_in_range`, :func:`out_of_range_time`,
  :func:`rebalance_count`, :func:`rebalance_frequency`, :func:`rebalance_costs`;
* risk-adjusted (:mod:`~clmm_bench.analysis.metrics.risk`) -- :func:`volatility`,
  :func:`sharpe_ratio`, :func:`sortino_ratio`, :func:`max_drawdown`.
"""

from .settings import (
    HOURLY_PERIODS_PER_YEAR,
    FREQUENCY_PERIODS_PER_YEAR,
    normalise_frequency,
    periods_per_year,
    periods_per_year_from_dataset,
    periods_per_year_for_dataset,
    parse_dataset_name,
)
from .stats import (
    average_ranks,
    compound_return,
    corr_pvalue,
    lag1_autocorrelation,
    partial_correlation,
    pearson,
    spearman,
)
from .returns import total_return, fee_income
from .decomposition import PnLDecomposition, pnl_decomposition
from .il import impermanent_loss
from .activity import (
    time_in_range,
    out_of_range_time,
    rebalance_costs,
    rebalance_count,
    rebalance_frequency,
    capital_efficiency,
)
from .risk import volatility, sharpe_ratio, sortino_ratio, max_drawdown
from .deflated_sharpe import (
    DSRResult,
    deflated_sharpe_ratio,
    effective_n,
    expected_max_sharpe,
    per_observation_sharpe,
    return_moments,
)
from .cscv import PBOResult, market_neutral, pbo
from .predictable_loss import predictable_loss, realized_variance

__all__ = [
    # settings / frequency
    "HOURLY_PERIODS_PER_YEAR",
    "FREQUENCY_PERIODS_PER_YEAR",
    "normalise_frequency",
    "periods_per_year",
    "periods_per_year_from_dataset",
    "periods_per_year_for_dataset",
    "parse_dataset_name",
    "pearson",
    "average_ranks",
    "compound_return",
    "corr_pvalue",
    "lag1_autocorrelation",
    "partial_correlation",
    "spearman",
    # return / PnL
    "total_return",
    "fee_income",
    "PnLDecomposition",
    "pnl_decomposition",
    # impermanent loss
    "impermanent_loss",
    # capital efficiency + activity
    "time_in_range",
    "out_of_range_time",
    "rebalance_costs",
    "rebalance_count",
    "rebalance_frequency",
    "capital_efficiency",
    # risk-adjusted
    "volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    # deflated Sharpe (multiple-testing correction)
    "DSRResult",
    "deflated_sharpe_ratio",
    "effective_n",
    "expected_max_sharpe",
    "per_observation_sharpe",
    "return_moments",
    # probability of backtest overfitting (CSCV)
    "PBOResult",
    "pbo",
    "market_neutral",
    # predictable loss (Cartea et al. 2024)
    "predictable_loss",
    "realized_variance",
]
