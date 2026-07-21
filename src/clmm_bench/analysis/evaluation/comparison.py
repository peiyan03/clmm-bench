"""Multi-strategy comparison harness: run the taxonomy under common assumptions.

Pure computation -- returns structured :class:`StrategyResult` records (the full
metric panel) as data. Presentation lives in :mod:`clmm_bench.analysis.reporting`.
"""

from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

from ...core.pool import Pool
from ...data.base import DataSource
from ...system.engine import SimulationEngine
from ..metrics import (
    HOURLY_PERIODS_PER_YEAR,
    PnLDecomposition,
    capital_efficiency,
    fee_income,
    impermanent_loss,
    max_drawdown,
    out_of_range_time,
    pnl_decomposition,
    rebalance_costs,
    rebalance_count,
    rebalance_frequency,
    sharpe_ratio,
    sortino_ratio,
    time_in_range,
    total_return,
    volatility,
)
from ...system.strategies.base import Strategy


@dataclass(frozen=True)
class StrategyResult:
    """The full metric panel for one strategy run (monetary values in token1)."""

    name: str
    bars: int
    total_return: float
    fee_income: float
    impermanent_loss: float
    capital_efficiency: float
    time_in_range: float
    out_of_range_time: float
    rebalance_count: int
    rebalance_frequency: float
    rebalance_costs: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    pnl: PnLDecomposition


def compare_strategies(
    source_factory: Callable[[], DataSource],
    strategies: Sequence[Tuple[str, Callable[[], Strategy]]],
    pool: Pool,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    rebalance_gas_cost: float = 0.0,
    periods_per_year: float = HOURLY_PERIODS_PER_YEAR,
) -> List[StrategyResult]:
    """Run every strategy on a fresh data source under common assumptions.

    ``source_factory`` is called once per strategy to obtain a fresh
    :class:`~clmm_bench.data.base.DataSource` (streams are single-use), so the
    harness is data-source-agnostic (historical or synthetic). ``periods_per_year``
    annualises the risk metrics. Returns pure data -- no printing, no plotting.
    """
    results: List[StrategyResult] = []
    for name, make_strategy in strategies:
        records = SimulationEngine(
            source_factory(),
            make_strategy(),
            pool,
            initial_capital=initial_capital,
            rebalance_cost_pct=rebalance_cost_pct,
            rebalance_gas_cost=rebalance_gas_cost,
        ).run()
        if not records:
            raise ValueError(f"strategy {name!r}: no market bars in the data source")
        results.append(
            StrategyResult(
                name=name,
                bars=len(records),
                total_return=total_return(records, initial_capital),
                fee_income=fee_income(records),
                impermanent_loss=impermanent_loss(records),
                capital_efficiency=capital_efficiency(records, initial_capital),
                time_in_range=time_in_range(records),
                out_of_range_time=out_of_range_time(records),
                rebalance_count=rebalance_count(records),
                rebalance_frequency=rebalance_frequency(records, periods_per_year),
                rebalance_costs=rebalance_costs(records),
                volatility=volatility(records, periods_per_year),
                sharpe_ratio=sharpe_ratio(records, periods_per_year),
                sortino_ratio=sortino_ratio(records, periods_per_year),
                max_drawdown=max_drawdown(records),
                pnl=pnl_decomposition(records, initial_capital),
            )
        )
    return results
