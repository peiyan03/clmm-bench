"""In-sample strategy selection: score configurations, pick the best, and build
the daily-return matrix the diagnostics consume."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from ...core.pool import Pool
from ...data._paths import data_path_for_pool
from ...data.base import DataSource
from ...data.historical import HistoricalParquetSource
from ...data.pools import get_pool
from ...system.engine import SimulationEngine, StepRecord
from ..metrics import HOURLY_PERIODS_PER_YEAR
from .comparison import StrategyResult, compare_strategies
from .grid import StrategyConfig, as_strategy_specs, default_reset_grid


@dataclass(frozen=True)
class ScoredConfigResult:
    """One strategy config plus its evaluation result."""

    config: StrategyConfig
    result: StrategyResult


def evaluate_configs(
    source_factory: Callable[[], DataSource],
    configs: Sequence[StrategyConfig],
    pool: Pool,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    rebalance_gas_cost: float = 0.0,
    periods_per_year: float = HOURLY_PERIODS_PER_YEAR,
) -> tuple[ScoredConfigResult, ...]:
    """Evaluate a parameter grid over one data window."""
    if not configs:
        raise ValueError("configs must not be empty")
    results = compare_strategies(
        source_factory,
        as_strategy_specs(configs),
        pool,
        initial_capital=initial_capital,
        rebalance_cost_pct=rebalance_cost_pct,
        rebalance_gas_cost=rebalance_gas_cost,
        periods_per_year=periods_per_year,
    )
    return tuple(
        ScoredConfigResult(config=config, result=result)
        for config, result in zip(configs, results)
    )


def daily_returns_from_records(
    records: Sequence[StepRecord], initial_capital: float
) -> List[float]:
    """Daily total-wealth returns from a run's per-step records.

    Groups records by UTC calendar day, takes each day's last ``total_value``,
    and returns day-over-day simple returns with the first day measured against
    ``initial_capital``. Used to build the many-observation return series that
    the CSCV/PBO and Deflated-Sharpe diagnostics consume (a monthly aggregate is
    too coarse -- it induces a fixed-total artifact in cross-validation).
    """
    if not records or initial_capital <= 0:
        return []
    order: List = []
    day_last: dict = {}
    for record in records:
        day = datetime.fromtimestamp(record.timestamp, tz=timezone.utc).date()
        if day not in day_last:
            order.append(day)
        day_last[day] = record.total_value
    values = [initial_capital] + [day_last[day] for day in order]
    return [
        values[i] / values[i - 1] - 1.0 if values[i - 1] != 0 else 0.0
        for i in range(1, len(values))
    ]


def config_daily_returns(
    source_factory: Callable[[], DataSource],
    config: StrategyConfig,
    pool: Pool,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    rebalance_gas_cost: float = 0.0,
) -> List[float]:
    """Run one config over the data source and return its daily wealth returns.

    All configs run on the same bars, so their daily series share the same
    calendar days and are row-aligned -- exactly what the CSCV matrix needs.
    """
    records = SimulationEngine(
        source_factory(),
        config.make_strategy(),
        pool,
        initial_capital=initial_capital,
        rebalance_cost_pct=rebalance_cost_pct,
        rebalance_gas_cost=rebalance_gas_cost,
    ).run()
    if not records:
        raise ValueError("config {!r}: no market bars in the data source".format(config.name))
    return daily_returns_from_records(records, initial_capital)


def daily_return_matrix(
    pool_key: str,
    start: str,
    end: str,
    data_dir: Optional[Path] = None,
    granularity: str = "hour",
    quick: bool = False,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    rebalance_gas_cost: float = 0.0,
) -> Tuple[List[List[float]], Tuple[str, ...]]:
    """Return the ``(day x config)`` daily-return matrix for a pool's reset grid.

    Runs every config in :func:`default_reset_grid` once, continuously, over the
    same bars of ``pool_key``'s Parquet, and stacks their row-aligned daily wealth
    returns (via :func:`config_daily_returns`). This is the dense matrix the CSCV /
    PBO and Deflated-Sharpe diagnostics consume.
    """
    pool_spec = get_pool(pool_key)
    data_path = data_path_for_pool(pool_key, granularity, data_dir)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    configs = default_reset_grid(quick)
    config_names = tuple(config.name for config in configs)
    liquidity_scale = getattr(pool_spec, "liquidity_scale", 1.0)
    reindex = "hour" if granularity == "hour" else None
    pool = pool_spec.to_pool()

    def source_factory():
        return HistoricalParquetSource(
            str(data_path), liquidity_scale=liquidity_scale,
            start=start, end=end, reindex=reindex,
        )

    series = [
        config_daily_returns(
            source_factory, config, pool,
            initial_capital=initial_capital, rebalance_cost_pct=rebalance_cost_pct,
            rebalance_gas_cost=rebalance_gas_cost,
        )
        for config in configs
    ]
    lengths = {len(s) for s in series}
    if len(lengths) != 1:
        raise ValueError("configs produced misaligned daily series: lengths {}".format(sorted(lengths)))
    n_days = lengths.pop()
    if n_days == 0:
        raise ValueError("no daily observations in [{}, {})".format(start, end))
    matrix = [[series[n][t] for n in range(len(series))] for t in range(n_days)]
    return matrix, config_names


def select_best(
    results: Sequence[ScoredConfigResult],
    objective: str = "total_return",
    higher_is_better: bool = True,
) -> ScoredConfigResult:
    """Select the best config by a numeric ``StrategyResult`` field."""
    if not results:
        raise ValueError("results must not be empty")
    if not hasattr(results[0].result, objective):
        raise ValueError(f"unknown objective: {objective!r}")

    def score(row: ScoredConfigResult) -> float:
        value = getattr(row.result, objective)
        if not isinstance(value, (int, float)):
            raise ValueError(f"objective {objective!r} is not numeric")
        return float(value)

    return max(results, key=score) if higher_is_better else min(results, key=score)
