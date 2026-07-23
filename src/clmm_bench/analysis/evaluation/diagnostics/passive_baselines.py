"""Per-pool passive baselines: what a never-rebalanced position earns.

The searched grid is reset strategies only, and the walk-forward baseline it reports
against (``reset_w0.100_exit``) is itself a reset config. This driver adds the other
reference point: a passive position opened once at each grid width and held for the
whole window, under the same capital, fee and cost assumptions as everything else.

It is a *baseline*, never a search candidate -- see
:func:`clmm_bench.analysis.evaluation.grid.passive_baseline_grid` for why that
distinction matters to the reported statistics.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

from .._progress import emit as _emit
from ....data._paths import data_path_for_pool
from ....data.historical import HistoricalParquetSource
from ....data.pools import get_pool
from ...metrics import periods_per_year_for_dataset
from ..comparison import StrategyResult, compare_strategies
from ..grid import as_strategy_specs, passive_baseline_grid


@dataclass(frozen=True)
class PoolPassiveBaselines:
    """The passive panel for one pool over the full study window."""

    pool_key: str
    pool_label: str
    bars: int
    results: tuple


def run_pool_passive_baselines(
    pool_key: str,
    start: str = "2023-07-01T00:00:00Z",
    end: str = "2026-06-01T00:00:00Z",
    data_dir: Optional[Path] = None,
    granularity: str = "hour",
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    rebalance_gas_cost: float = 0.0,
    widths: Optional[Sequence[float]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> PoolPassiveBaselines:
    """Run every passive width over ``pool_key``'s full window in one pass.

    No folds and no selection: a passive position has nothing to select. The cost
    arguments are accepted and forwarded so the run is like-for-like with the grid,
    though a passive strategy never rebalances and so never incurs them.
    """
    pool_spec = get_pool(pool_key)
    path = data_path_for_pool(pool_key, granularity, data_dir)
    configs = passive_baseline_grid() if widths is None else passive_baseline_grid(widths)
    _emit(progress, "  passive baselines: {} widths...".format(len(configs)))

    # Only the hourly cadence gets the D-018 quiet-hour reindex. Expanding a
    # daily file onto an hourly grid would fabricate ~23 zero-volume ffilled bars
    # per real bar and then mismatch the filename-derived periods_per_year.
    #
    # This must match the reset-family runners (pool_evaluation, selection,
    # regime) exactly. Passive results are reported alongside the searched grid,
    # so both families have to be simulated over the same bar index. Omitting it
    # silently replays the raw rows instead of the gap-free hourly calendar,
    # which changes the bar count, the volatility and the entry price.
    reindex = "hour" if granularity == "hour" else None

    def source_factory() -> HistoricalParquetSource:
        return HistoricalParquetSource(
            str(path),
            liquidity_scale=getattr(pool_spec, "liquidity_scale", 1.0),
            start=start,
            end=end,
            reindex=reindex,
        )

    results = compare_strategies(
        source_factory,
        as_strategy_specs(configs),
        pool_spec.to_pool(),
        initial_capital=initial_capital,
        rebalance_cost_pct=rebalance_cost_pct,
        rebalance_gas_cost=rebalance_gas_cost,
        periods_per_year=periods_per_year_for_dataset(path.name),
    )
    _emit(progress, "  passive done: best={} return={:.4f}".format(
        max(results, key=lambda r: r.total_return).name,
        max(r.total_return for r in results),
    ))
    return PoolPassiveBaselines(
        pool_key=pool_key,
        pool_label=pool_spec.label,
        bars=results[0].bars,
        results=tuple(results),
    )
