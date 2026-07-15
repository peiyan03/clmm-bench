"""Config scoring and in-sample selection utilities."""

from dataclasses import dataclass
from typing import Callable, Sequence

from ..core.pool import Pool
from ..data.base import DataSource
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
