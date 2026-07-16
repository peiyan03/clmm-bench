"""All-pool grid and walk-forward evaluation for the D-015 audit.

This is the first research-facing runner above the smoke baseline. It reads
cleaned Parquet data, applies the D-018 hourly decision cadence, selects the
best reset-strategy parameters in-sample, and reports out-of-sample results.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Callable, Mapping, Optional, Sequence

from clmm_bench import HistoricalParquetSource, metrics
from clmm_bench.data.pools import POOL_REGISTRY, get_pool
from clmm_bench.evaluation import (
    DEFAULT_RESET_THRESHOLDS,
    DEFAULT_RESET_WIDTHS,
    QUICK_RESET_THRESHOLDS,
    QUICK_RESET_WIDTHS,
    ScoredConfigResult,
    StrategyConfig,
    default_reset_grid,
    evaluate_configs,
    make_walk_forward_folds,
    select_best,
    snap_to_month_start,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY_ROOT / "data"
CLEAN_DATA_DIR = DATA_DIR / "clean"
RESULTS_DIR = REPOSITORY_ROOT / "experiments" / "results" / "evaluation"
DEFAULT_GRANULARITY = "hour"
MAIN_STUDY_POOLS = (
    "dai_usdc_001",
    "usdc_weth_005",
    "usdc_weth_030",
    "wbtc_weth_005",
    "wsteth_weth_001",
)
SPARSE_POOL = "usdc_weth_001"
DEFAULT_START = "2023-07-01T00:00:00Z"
DEFAULT_END = "2026-06-01T00:00:00Z"
# Grid constants live in the library so the PBO runner searches the same sweep.
NORMAL_WIDTHS = DEFAULT_RESET_WIDTHS
NORMAL_THRESHOLDS = DEFAULT_RESET_THRESHOLDS
QUICK_WIDTHS = QUICK_RESET_WIDTHS
QUICK_THRESHOLDS = QUICK_RESET_THRESHOLDS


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
    baseline_test_return: float
    oos_gap: float
    oracle_gap: float
    baseline_gap: float
    selected_equals_oracle: bool
    selected_underperforms_baseline: bool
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
    avg_baseline_return: float
    avg_oos_gap: float
    avg_oracle_gap: float
    avg_baseline_gap: float
    oracle_match_count: int
    baseline_underperformance_count: int
    avg_rebalance_count: float
    avg_max_drawdown: float


def default_data_dir() -> Path:
    """Prefer cleaned analysis files when available."""
    if CLEAN_DATA_DIR.is_dir() and any(CLEAN_DATA_DIR.glob("*.parquet")):
        return CLEAN_DATA_DIR
    return DATA_DIR


def data_path_for_pool(
    pool_key: str,
    granularity: str = DEFAULT_GRANULARITY,
    data_dir: Optional[Path] = None,
) -> Path:
    """Return the expected local Parquet path for ``pool_key``."""
    get_pool(pool_key)
    base = default_data_dir() if data_dir is None else Path(data_dir)
    return base / "{}_{}.parquet".format(pool_key, granularity)


def build_grid(quick: bool = False) -> tuple[StrategyConfig, ...]:
    """Return the configured reset-strategy grid (shared canonical sweep)."""
    return default_reset_grid(quick)


def default_pools(include_sparse: bool = False) -> tuple[str, ...]:
    """Return the default study pool keys."""
    pools = list(MAIN_STUDY_POOLS)
    if include_sparse:
        pools.append(SPARSE_POOL)
    return tuple(pools)


def run_pool_evaluation(
    pool_key: str,
    data_dir: Optional[Path] = None,
    granularity: str = DEFAULT_GRANULARITY,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    train_months: int = 6,
    test_months: int = 3,
    step_months: int = 1,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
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
    periods_per_year = _periods_per_year(data_path.name)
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
        periods_per_year=periods_per_year,
    )
    full_best = select_best(full_results, objective=objective)
    _emit(progress, "  full-sample done: best={} return={}".format(
        full_best.config.name,
        _fmt(full_best.result.total_return),
    ))
    baseline_config = _baseline_config(configs)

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
            periods_per_year=periods_per_year,
        )
        selected_train = select_best(train_results, objective, True)
        test_results = evaluate_configs(
            lambda fold=fold: source_factory(fold.test_start, fold.test_end),
            configs,
            pool_spec.to_pool(),
            initial_capital=initial_capital,
            rebalance_cost_pct=rebalance_cost_pct,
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
                    width=float(config.params["width"]),
                    rebalance_threshold=config.params["rebalance_threshold"],
                    train_return=train_row.result.total_return,
                    test_return=test_row.result.total_return,
                    train_rank=train_ranks[config.name],
                    test_rank=test_ranks[config.name],
                )
            )
        oracle = select_best(test_results, objective=objective)
        baseline = _result_for_config(test_results, baseline_config)
        test_return = selected_test.result.total_return
        oracle_return = oracle.result.total_return
        baseline_return = baseline.result.total_return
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
                baseline_test_return=baseline_return,
                oos_gap=test_return - selected_train.result.total_return,
                oracle_gap=test_return - oracle_return,
                baseline_gap=test_return - baseline_return,
                selected_equals_oracle=selected_train.config.name == oracle.config.name,
                selected_underperforms_baseline=test_return < baseline_return,
                rebalance_count=selected_test.result.rebalance_count,
                max_drawdown=selected_test.result.max_drawdown,
            )
        )
        _emit(progress, "      selected={} test_ret={} oracle_gap={} baseline_gap={}".format(
            selected_train.config.name,
            _fmt(test_return),
            _fmt(test_return - oracle_return),
            _fmt(test_return - baseline_return),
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
        avg_baseline_return=mean(row.baseline_test_return for row in folds_tuple),
        avg_oos_gap=mean(row.oos_gap for row in folds_tuple),
        avg_oracle_gap=mean(row.oracle_gap for row in folds_tuple),
        avg_baseline_gap=mean(row.baseline_gap for row in folds_tuple),
        oracle_match_count=sum(row.selected_equals_oracle for row in folds_tuple),
        baseline_underperformance_count=sum(row.selected_underperforms_baseline for row in folds_tuple),
        avg_rebalance_count=mean(row.rebalance_count for row in folds_tuple),
        avg_max_drawdown=mean(row.max_drawdown for row in folds_tuple),
    )


def render_pool_summary(summary: PoolEvaluationSummary) -> str:
    """Render one pool's fold-level summary as Markdown."""
    lines = [
        "### {} [{}]".format(summary.pool_label, summary.pool_key),
        "",
        "- data: `{}`".format(summary.data_path),
        "- bars after hourly reindex: {:,}".format(summary.bars),
        "- full-sample best: `{}` ({})".format(
            summary.full_sample_best_name,
            _fmt(summary.full_sample_best_return),
        ),
        "",
        "| fold | selected | train_ret | test_ret | oos_gap | oracle_gap | baseline_gap | rebalances | max_dd |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.folds:
        lines.append(
            "| {} | `{}` | {} | {} | {} | {} | {} | {} | {} |".format(
                row.fold,
                row.selected_name,
                _fmt(row.train_return),
                _fmt(row.test_return),
                _fmt(row.oos_gap),
                _fmt(row.oracle_gap),
                _fmt(row.baseline_gap),
                row.rebalance_count,
                _fmt(row.max_drawdown),
            )
        )
    return "\n".join(lines)


def render_cross_pool_summary(summaries: Sequence[PoolEvaluationSummary]) -> str:
    """Render the cross-pool research summary table."""
    lines = [
        "## Cross-pool summary",
        "",
        "| pool | bars | folds | full_best | avg_oos | avg_train | oos_gap | oracle_gap | baseline_gap | oracle_matches | baseline_losses | avg_rebal | avg_max_dd |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            "| `{}` | {:,} | {} | `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row.pool_key,
                row.bars,
                len(row.folds),
                row.full_sample_best_name,
                _fmt(row.avg_oos_return),
                _fmt(row.avg_train_return),
                _fmt(row.avg_oos_gap),
                _fmt(row.avg_oracle_gap),
                _fmt(row.avg_baseline_gap),
                row.oracle_match_count,
                row.baseline_underperformance_count,
                _fmt(row.avg_rebalance_count),
                _fmt(row.avg_max_drawdown),
            )
        )
    return "\n".join(lines)


def render_report(summaries: Sequence[PoolEvaluationSummary], config: Mapping[str, object]) -> str:
    """Render the full persisted Markdown report."""
    lines = [
        "# CLMM-Bench all-pool evaluation",
        "",
        "- data dir: `{}`".format(config["data_dir"]),
        "- window: {} to {}".format(config["start"], config["end"]),
        "- schedule: {}m train / {}m test / {}m step".format(
            config["train_months"],
            config["test_months"],
            config["step_months"],
        ),
        "- grid size: {} configs".format(config["grid_size"]),
        "- objective: `{}`".format(config["objective"]),
        "",
    ]
    for summary in summaries:
        lines.append(render_pool_summary(summary))
        lines.append("")
    lines.append(render_cross_pool_summary(summaries))
    return "\n".join(lines)


def write_outputs(
    summaries: Sequence[PoolEvaluationSummary],
    output_dir: Path,
    config: Mapping[str, object],
) -> None:
    """Persist CSV, JSON, and Markdown artifacts for one evaluation run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", config)
    _write_cross_pool_csv(output_dir / "cross_pool_summary.csv", summaries)
    _write_fold_csv(output_dir / "fold_summary.csv", summaries)
    _write_fold_grid_csv(output_dir / "fold_grid_results.csv", summaries)
    _write_full_sample_grid_csv(output_dir / "full_sample_grid.csv", summaries)
    (output_dir / "report.md").write_text(render_report(summaries, config), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY),
                        help="pool key to evaluate; repeatable")
    parser.add_argument("--include-sparse", action="store_true",
                        help="include usdc_weth_001 in the default pool set")
    parser.add_argument("--data-dir", type=Path,
                        help="directory containing <pool>_<granularity>.parquet")
    parser.add_argument("--granularity", default=DEFAULT_GRANULARITY, choices=["hour", "day"])
    parser.add_argument("--start", default=DEFAULT_START, help="inclusive UTC start")
    parser.add_argument("--end", default=DEFAULT_END, help="exclusive UTC end")
    parser.add_argument("--train-months", type=int)
    parser.add_argument("--test-months", type=int)
    parser.add_argument("--step-months", type=int)
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--rebalance-cost-pct", type=float, default=0.0005)
    parser.add_argument("--objective", default="total_return")
    parser.add_argument("--output-dir", type=Path,
                        help="directory for CSV/JSON/Markdown outputs; "
                             "default: results/evaluation/<utc timestamp>")
    parser.add_argument("--quick", action="store_true",
                        help="use a small grid and 1m train / 1m test defaults")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    train_months = args.train_months if args.train_months is not None else (1 if args.quick else 6)
    test_months = args.test_months if args.test_months is not None else (1 if args.quick else 3)
    step_months = args.step_months if args.step_months is not None else 1
    pools = tuple(args.pool) if args.pool else default_pools(args.include_sparse)
    data_dir = args.data_dir or default_data_dir()
    output_dir = args.output_dir or _default_output_dir()
    grid_size = len(build_grid(args.quick))
    # Folds are built on the month grid, so a non-month-aligned window is silently
    # rounded down. Record the window that actually runs, and say so if it differs.
    effective_start = snap_to_month_start(args.start)
    effective_end = snap_to_month_start(args.end)

    print("CLMM-Bench all-pool evaluation", flush=True)
    print("results: {}".format(output_dir), flush=True)
    print("pools: {}".format(len(pools)), flush=True)
    print("grid: {} configs".format(grid_size), flush=True)
    print("schedule: {}m train / {}m test / {}m step".format(
        train_months,
        test_months,
        step_months,
    ), flush=True)
    if (effective_start, effective_end) != (args.start, args.end):
        print("note: window snapped to month boundaries: {} -> {} "
              "(requested {} -> {})".format(
                  effective_start, effective_end, args.start, args.end), flush=True)
    print("", flush=True)

    def progress(message: str) -> None:
        print(message, flush=True)

    try:
        summaries = []
        for index, pool in enumerate(pools, start=1):
            print("[{}/{}] {}".format(index, len(pools), pool), flush=True)
            summary = run_pool_evaluation(
                pool,
                data_dir=data_dir,
                granularity=args.granularity,
                start=args.start,
                end=args.end,
                train_months=train_months,
                test_months=test_months,
                step_months=step_months,
                initial_capital=args.capital,
                rebalance_cost_pct=args.rebalance_cost_pct,
                objective=args.objective,
                quick=args.quick,
                progress=progress,
            )
            summaries.append(summary)
            print("  done: avg_oos={} oos_gap={} oracle_matches={}/{}".format(
                _fmt(summary.avg_oos_return),
                _fmt(summary.avg_oos_gap),
                summary.oracle_match_count,
                len(summary.folds),
            ), flush=True)
            print("", flush=True)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    config = {
        "pools": list(pools),
        "data_dir": str(data_dir),
        "granularity": args.granularity,
        "start": args.start,
        "end": args.end,
        "effective_start": effective_start,
        "effective_end": effective_end,
        "train_months": train_months,
        "test_months": test_months,
        "step_months": step_months,
        "capital": args.capital,
        "rebalance_cost_pct": args.rebalance_cost_pct,
        "objective": args.objective,
        "quick": args.quick,
        "grid_size": grid_size,
        "widths": list(QUICK_WIDTHS if args.quick else NORMAL_WIDTHS),
        "thresholds": list(QUICK_THRESHOLDS if args.quick else NORMAL_THRESHOLDS),
    }
    write_outputs(summaries, output_dir, config)

    print("saved artifacts: {}".format(output_dir), flush=True)
    print()
    print(render_cross_pool_summary(summaries))
    return 0


def _baseline_config(configs: Sequence[StrategyConfig]) -> StrategyConfig:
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
    raise ValueError("baseline config was not evaluated: {}".format(config.name))


def _periods_per_year(dataset_name: str) -> float:
    try:
        return metrics.periods_per_year_from_dataset(dataset_name)
    except ValueError:
        return metrics.HOURLY_PERIODS_PER_YEAR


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


def _emit(progress: Optional[Callable[[str], None]], message: str) -> None:
    if progress is not None:
        progress(message)


def _short_date(value: str) -> str:
    return value[:10]


def _default_output_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS_DIR / stamp


def _write_json(path: Path, data: Mapping[str, object]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_cross_pool_csv(path: Path, summaries: Sequence[PoolEvaluationSummary]) -> None:
    fieldnames = [
        "pool",
        "pool_label",
        "data_path",
        "bars",
        "folds",
        "full_sample_best",
        "full_sample_best_return",
        "avg_oos_return",
        "avg_train_return",
        "avg_oos_gap",
        "avg_oracle_return",
        "avg_oracle_gap",
        "avg_baseline_return",
        "avg_baseline_gap",
        "oracle_match_count",
        "baseline_underperformance_count",
        "avg_rebalance_count",
        "avg_max_drawdown",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summaries:
            writer.writerow({
                "pool": row.pool_key,
                "pool_label": row.pool_label,
                "data_path": str(row.data_path),
                "bars": row.bars,
                "folds": len(row.folds),
                "full_sample_best": row.full_sample_best_name,
                "full_sample_best_return": row.full_sample_best_return,
                "avg_oos_return": row.avg_oos_return,
                "avg_train_return": row.avg_train_return,
                "avg_oos_gap": row.avg_oos_gap,
                "avg_oracle_return": row.avg_oracle_return,
                "avg_oracle_gap": row.avg_oracle_gap,
                "avg_baseline_return": row.avg_baseline_return,
                "avg_baseline_gap": row.avg_baseline_gap,
                "oracle_match_count": row.oracle_match_count,
                "baseline_underperformance_count": row.baseline_underperformance_count,
                "avg_rebalance_count": row.avg_rebalance_count,
                "avg_max_drawdown": row.avg_max_drawdown,
            })


def _write_fold_csv(path: Path, summaries: Sequence[PoolEvaluationSummary]) -> None:
    fieldnames = [
        "pool",
        "fold",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
        "selected_config",
        "train_return",
        "test_return",
        "oos_gap",
        "oracle_config",
        "oracle_test_return",
        "oracle_gap",
        "baseline_test_return",
        "baseline_gap",
        "selected_equals_oracle",
        "selected_underperforms_baseline",
        "rebalance_count",
        "max_drawdown",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            for row in summary.folds:
                writer.writerow({
                    "pool": summary.pool_key,
                    "fold": row.fold,
                    "train_start": row.train_start,
                    "train_end": row.train_end,
                    "test_start": row.test_start,
                    "test_end": row.test_end,
                    "selected_config": row.selected_name,
                    "train_return": row.train_return,
                    "test_return": row.test_return,
                    "oos_gap": row.oos_gap,
                    "oracle_config": row.oracle_name,
                    "oracle_test_return": row.oracle_test_return,
                    "oracle_gap": row.oracle_gap,
                    "baseline_test_return": row.baseline_test_return,
                    "baseline_gap": row.baseline_gap,
                    "selected_equals_oracle": row.selected_equals_oracle,
                    "selected_underperforms_baseline": row.selected_underperforms_baseline,
                    "rebalance_count": row.rebalance_count,
                    "max_drawdown": row.max_drawdown,
                })


def _write_fold_grid_csv(path: Path, summaries: Sequence[PoolEvaluationSummary]) -> None:
    fieldnames = [
        "pool",
        "fold",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
        "config",
        "width",
        "rebalance_threshold",
        "train_return",
        "test_return",
        "train_rank",
        "test_rank",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            for row in summary.fold_grid_results:
                writer.writerow({
                    "pool": summary.pool_key,
                    "fold": row.fold,
                    "train_start": row.train_start,
                    "train_end": row.train_end,
                    "test_start": row.test_start,
                    "test_end": row.test_end,
                    "config": row.config_name,
                    "width": row.width,
                    "rebalance_threshold": row.rebalance_threshold,
                    "train_return": row.train_return,
                    "test_return": row.test_return,
                    "train_rank": row.train_rank,
                    "test_rank": row.test_rank,
                })


def _write_full_sample_grid_csv(path: Path, summaries: Sequence[PoolEvaluationSummary]) -> None:
    fieldnames = [
        "pool",
        "config",
        "width",
        "rebalance_threshold",
        "bars",
        "total_return",
        "fee_income",
        "impermanent_loss",
        "capital_efficiency",
        "time_in_range",
        "rebalance_count",
        "rebalance_costs",
        "volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            for scored in summary.full_sample_results:
                result = scored.result
                writer.writerow({
                    "pool": summary.pool_key,
                    "config": scored.config.name,
                    "width": scored.config.params.get("width"),
                    "rebalance_threshold": scored.config.params.get("rebalance_threshold"),
                    "bars": result.bars,
                    "total_return": result.total_return,
                    "fee_income": result.fee_income,
                    "impermanent_loss": result.impermanent_loss,
                    "capital_efficiency": result.capital_efficiency,
                    "time_in_range": result.time_in_range,
                    "rebalance_count": result.rebalance_count,
                    "rebalance_costs": result.rebalance_costs,
                    "volatility": result.volatility,
                    "sharpe_ratio": result.sharpe_ratio,
                    "sortino_ratio": result.sortino_ratio,
                    "max_drawdown": result.max_drawdown,
                })


if __name__ == "__main__":
    raise SystemExit(main())
