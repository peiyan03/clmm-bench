"""Config scoring and in-sample selection utilities."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, List, Sequence

from ..core.pool import Pool
from ..data.base import DataSource
from ..engine import SimulationEngine, StepRecord
from ..metrics import HOURLY_PERIODS_PER_YEAR
from .comparison import StrategyResult, compare_strategies
from .grid import StrategyConfig, as_strategy_specs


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
    ).run()
    if not records:
        raise ValueError("config {!r}: no market bars in the data source".format(config.name))
    return daily_returns_from_records(records, initial_capital)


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
