"""Per-pool full-sample + walk-forward evaluation driver for the D-015 audit.

Selects the best reset-strategy parameters in-sample and reports out-of-sample
results, oracle/fixed-reference gaps, and per-fold grid ranks. Pure computation
returning a :class:`PoolEvaluationSummary`; serialization lives in
:mod:`clmm_bench.analysis.reporting`.

The **fixed reference** here is a single untuned member of the searched reset grid
(see :func:`_fixed_reference_config`). It answers "did *tuning* the reset parameters
help?" and must not be confused with the **passive baseline** of
:mod:`.passive_baselines`, which is a different strategy family, is deliberately
absent from the searched grid, and answers "did *rebalancing at all* help?".
"""

from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable, Mapping, Optional, Sequence

from ....data.historical import HistoricalParquetSource
from ....data.pools import get_pool
from ....data._paths import data_path_for_pool
from ...metrics import periods_per_year_for_dataset
from .._progress import emit as _emit
from ..grid import StrategyConfig, default_reset_grid
from ..selection import ScoredConfigResult, evaluate_configs, select_best
from ..scope import MAIN_STUDY_POOLS, SPARSE_POOL
from ..walk_forward import make_walk_forward_folds

DEFAULT_GRANULARITY = "hour"


@dataclass(frozen=True)
class FoldSummary:
    """Compact report row for one walk-forward fold."""

    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    selected_name: str
    train_return: float
    test_return: float
    oracle_name: str
    oracle_test_return: float
    fixed_reference_test_return: float
    oos_gap: float
    oracle_gap: float
    fixed_reference_gap: float
    selected_equals_oracle: bool
    selected_underperforms_fixed_reference: bool
    rebalance_count: int
    max_drawdown: float


@dataclass(frozen=True)
class FoldGridResult:
    """One config's train/test result inside one walk-forward fold."""

    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    config_name: str
    width: float
    rebalance_threshold: Optional[float]
    train_return: float
    test_return: float
    train_rank: float
    test_rank: float


@dataclass(frozen=True)
class PoolEvaluationSummary:
    """Compact report for one pool's full-sample and walk-forward results."""

    pool_key: str
    pool_label: str
    data_path: Path
    bars: int
    folds: tuple[FoldSummary, ...]
    fold_grid_results: tuple[FoldGridResult, ...]
    full_sample_results: tuple[ScoredConfigResult, ...]
    full_sample_best_name: str
    full_sample_best_return: float
    avg_train_return: float
    avg_oos_return: float
    avg_oracle_return: float
    avg_fixed_reference_return: float
    avg_oos_gap: float
    avg_oracle_gap: float
    avg_fixed_reference_gap: float
    oracle_match_count: int
    fixed_reference_underperformance_count: int
    avg_rebalance_count: float
    avg_max_drawdown: float


def build_grid(quick: bool = False) -> tuple[StrategyConfig, ...]:
    """Return the configured reset-strategy grid (shared canonical sweep)."""
    return default_reset_grid(quick)


def run_pool_evaluation(
    pool_key: str,
    data_dir: Optional[Path] = None,
    granularity: str = DEFAULT_GRANULARITY,
    start: str = "2023-07-01T00:00:00Z",
    end: str = "2026-06-01T00:00:00Z",
    train_months: int = 6,
    test_months: int = 3,
    step_months: int = 1,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    rebalance_gas_cost: float = 0.0,
    objective: str = "total_return",
    quick: bool = False,
    progress: Optional[Callable[[str], None]] = None,
) -> PoolEvaluationSummary:
    """Run full-sample selection and walk-forward evaluation for one pool."""
    pool_spec = get_pool(pool_key)
    data_path = data_path_for_pool(pool_key, granularity, data_dir)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)

    configs = build_grid(quick)
    folds = make_walk_forward_folds(start, end, train_months, test_months, step_months)
    periods_per_year = periods_per_year_for_dataset(data_path.name)
    _emit(progress, "  full-sample grid: {} configs...".format(len(configs)))

    # Only the hourly cadence gets the D-018 quiet-hour reindex. Expanding a
    # daily file onto an hourly grid would fabricate ~23 zero-volume ffilled bars
    # per real bar and then mismatch the filename-derived periods_per_year.
    reindex = "hour" if granularity == "hour" else None

    def source_factory(window_start: Optional[str] = None, window_end: Optional[str] = None):
        return HistoricalParquetSource(
            str(data_path),
            liquidity_scale=getattr(pool_spec, "liquidity_scale", 1.0),
            start=window_start,
            end=window_end,
            reindex=reindex,
        )

    full_results = evaluate_configs(
        lambda: source_factory(start, end),
        configs,
        pool_spec.to_pool(),
        initial_capital=initial_capital,
        rebalance_cost_pct=rebalance_cost_pct,
        rebalance_gas_cost=rebalance_gas_cost,
        periods_per_year=periods_per_year,
    )
    full_best = select_best(full_results, objective=objective)
    _emit(progress, "  full-sample done: best={} return={}".format(
        full_best.config.name,
        _fmt(full_best.result.total_return),
    ))
    fixed_reference_config = _fixed_reference_config(configs)

    fold_summaries = []
    fold_grid_results = []
    _emit(progress, "  walk-forward: {} folds...".format(len(folds)))
    for index, fold in enumerate(folds, start=1):
        _emit(progress, "    fold {}/{} train {} -> {} test {} -> {}".format(
            index,
            len(folds),
            _short_date(fold.train_start),
            _short_date(fold.train_end),
            _short_date(fold.test_start),
            _short_date(fold.test_end),
        ))
        train_results = evaluate_configs(
            lambda fold=fold: source_factory(fold.train_start, fold.train_end),
            configs,
            pool_spec.to_pool(),
            initial_capital=initial_capital,
            rebalance_cost_pct=rebalance_cost_pct,
            rebalance_gas_cost=rebalance_gas_cost,
            periods_per_year=periods_per_year,
        )
        selected_train = select_best(train_results, objective, True)
        test_results = evaluate_configs(
            lambda fold=fold: source_factory(fold.test_start, fold.test_end),
            configs,
            pool_spec.to_pool(),
            initial_capital=initial_capital,
            rebalance_cost_pct=rebalance_cost_pct,
            rebalance_gas_cost=rebalance_gas_cost,
            periods_per_year=periods_per_year,
        )
        train_by_config = {row.config.name: row for row in train_results}
        test_by_config = {row.config.name: row for row in test_results}
        # The selected config is already in the full test-window sweep; look it
        # up rather than re-running an identical backtest for it.
        selected_test = test_by_config[selected_train.config.name]
        train_ranks = _rank_scores({
            row.config.name: row.result.total_return for row in train_results
        })
        test_ranks = _rank_scores({
            row.config.name: row.result.total_return for row in test_results
        })
        for config in configs:
            train_row = train_by_config[config.name]
            test_row = test_by_config[config.name]
            fold_grid_results.append(
                FoldGridResult(
                    fold=index,
                    train_start=fold.train_start,
                    train_end=fold.train_end,
                    test_start=fold.test_start,
                    test_end=fold.test_end,
                    config_name=config.name,
                    width=config.width,
                    rebalance_threshold=config.params["rebalance_threshold"],
                    train_return=train_row.result.total_return,
                    test_return=test_row.result.total_return,
                    train_rank=train_ranks[config.name],
                    test_rank=test_ranks[config.name],
                )
            )
        oracle = select_best(test_results, objective=objective)
        fixed_reference = _result_for_config(test_results, fixed_reference_config)
        test_return = selected_test.result.total_return
        oracle_return = oracle.result.total_return
        fixed_reference_return = fixed_reference.result.total_return
        fold_summaries.append(
            FoldSummary(
                fold=index,
                train_start=fold.train_start,
                train_end=fold.train_end,
                test_start=fold.test_start,
                test_end=fold.test_end,
                selected_name=selected_train.config.name,
                train_return=selected_train.result.total_return,
                test_return=test_return,
                oracle_name=oracle.config.name,
                oracle_test_return=oracle_return,
                fixed_reference_test_return=fixed_reference_return,
                oos_gap=test_return - selected_train.result.total_return,
                oracle_gap=test_return - oracle_return,
                fixed_reference_gap=test_return - fixed_reference_return,
                selected_equals_oracle=selected_train.config.name == oracle.config.name,
                selected_underperforms_fixed_reference=test_return < fixed_reference_return,
                rebalance_count=selected_test.result.rebalance_count,
                max_drawdown=selected_test.result.max_drawdown,
            )
        )
        _emit(progress, "      selected={} test_ret={} oracle_gap={} fixed_reference_gap={}".format(
            selected_train.config.name,
            _fmt(test_return),
            _fmt(test_return - oracle_return),
            _fmt(test_return - fixed_reference_return),
        ))

    folds_tuple = tuple(fold_summaries)
    return PoolEvaluationSummary(
        pool_key=pool_key,
        pool_label=pool_spec.label,
        data_path=data_path,
        bars=full_best.result.bars,
        folds=folds_tuple,
        fold_grid_results=tuple(fold_grid_results),
        full_sample_results=tuple(full_results),
        full_sample_best_name=full_best.config.name,
        full_sample_best_return=full_best.result.total_return,
        avg_train_return=mean(row.train_return for row in folds_tuple),
        avg_oos_return=mean(row.test_return for row in folds_tuple),
        avg_oracle_return=mean(row.oracle_test_return for row in folds_tuple),
        avg_fixed_reference_return=mean(row.fixed_reference_test_return for row in folds_tuple),
        avg_oos_gap=mean(row.oos_gap for row in folds_tuple),
        avg_oracle_gap=mean(row.oracle_gap for row in folds_tuple),
        avg_fixed_reference_gap=mean(row.fixed_reference_gap for row in folds_tuple),
        oracle_match_count=sum(row.selected_equals_oracle for row in folds_tuple),
        fixed_reference_underperformance_count=sum(row.selected_underperforms_fixed_reference for row in folds_tuple),
        avg_rebalance_count=mean(row.rebalance_count for row in folds_tuple),
        avg_max_drawdown=mean(row.max_drawdown for row in folds_tuple),
    )


def _fixed_reference_config(configs: Sequence[StrategyConfig]) -> StrategyConfig:
    """Return the untuned control config: a mid-grid width that re-centres on exit.

    This is a *member of the searched grid*, so ``fixed_reference_gap`` measures the
    value of the parameter search alone. For the cross-family control that never
    rebalances, see :func:`..grid.passive_baseline_grid`.
    """
    for config in configs:
        if config.name == "reset_w0.100_exit":
            return config
    return configs[0]


def _result_for_config(
    results: Sequence[ScoredConfigResult],
    config: StrategyConfig,
) -> ScoredConfigResult:
    for row in results:
        if row.config.name == config.name:
            return row
    raise ValueError("fixed-reference config was not evaluated: {}".format(config.name))


def _fmt(value: float) -> str:
    return "{:.4f}".format(value)


def _rank_scores(scores: Mapping[str, float]) -> dict[str, float]:
    """Return descending average ranks for scores; rank 1 is best."""
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ranks = {}
    index = 0
    while index < len(ordered):
        end = index + 1
        score = ordered[index][1]
        while end < len(ordered) and ordered[end][1] == score:
            end += 1
        avg_rank = (index + 1 + end) / 2
        for name, _score in ordered[index:end]:
            ranks[name] = avg_rank
        index = end
    return ranks


def _short_date(value: str) -> str:
    return value[:10]
