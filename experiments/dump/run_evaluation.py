"""All-pool grid and walk-forward evaluation for the D-015 audit.

This is the first research-facing runner above the smoke baseline. It reads
cleaned Parquet data, applies the D-018 hourly decision cadence, selects the
best reset-strategy parameters in-sample, and reports out-of-sample results.
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from clmm_bench.data.pools import POOL_REGISTRY
from clmm_bench.data._paths import REPO_ROOT, default_data_dir, data_path_for_pool
from clmm_bench.analysis.evaluation import (
    DEFAULT_RESET_THRESHOLD_FRACS,
    DEFAULT_RESET_WIDTHS,
    QUICK_RESET_THRESHOLD_FRACS,
    QUICK_RESET_WIDTHS,
    STUDY_END,
    STUDY_START,
    snap_to_month_start,
)
from clmm_bench.analysis.evaluation.capital import add_capital_args, resolver_from_args
from clmm_bench.analysis.evaluation.pool_evaluation import (
    build_grid,
    default_pools,
    run_pool_evaluation,
    _fmt,
)
from clmm_bench.analysis.reporting.bundle import (
    render_cross_pool_summary,
    write_evaluation_bundle as write_outputs,
)


RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "evaluation"
DEFAULT_GRANULARITY = "hour"
DEFAULT_START = STUDY_START
DEFAULT_END = STUDY_END
# Grid constants live in the library so the PBO runner searches the same sweep.
NORMAL_WIDTHS = DEFAULT_RESET_WIDTHS
NORMAL_THRESHOLD_FRACS = DEFAULT_RESET_THRESHOLD_FRACS
QUICK_WIDTHS = QUICK_RESET_WIDTHS
QUICK_THRESHOLD_FRACS = QUICK_RESET_THRESHOLD_FRACS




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
    parser.add_argument("--rebalance-cost-pct", type=float, default=0.0005,
                        help="swap cost per rebalance, fraction of swapped value")
    add_capital_args(parser)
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

    resolver = resolver_from_args(args, data_dir)
    per_pool_capital = []
    try:
        summaries = []
        for index, pool in enumerate(pools, start=1):
            print("[{}/{}] {}".format(index, len(pools), pool), flush=True)
            cap = resolver.resolve(pool)
            per_pool_capital.append(cap.as_config())
            print("  capital={:.6g} {}  gas={:.6g} {}".format(
                cap.initial_capital, cap.numeraire, cap.rebalance_gas_cost, cap.numeraire), flush=True)
            summary = run_pool_evaluation(
                pool,
                data_dir=data_dir,
                granularity=args.granularity,
                start=args.start,
                end=args.end,
                train_months=train_months,
                test_months=test_months,
                step_months=step_months,
                initial_capital=cap.initial_capital,
                rebalance_cost_pct=args.rebalance_cost_pct,
                rebalance_gas_cost=cap.rebalance_gas_cost,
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
        "capital_usd": args.capital_usd,
        "gas_frac": args.gas_frac,
        "capital_override": args.capital,
        "gas_override": args.rebalance_gas_cost,
        "per_pool_capital": per_pool_capital,
        "rebalance_cost_pct": args.rebalance_cost_pct,
        "objective": args.objective,
        "quick": args.quick,
        "grid_size": grid_size,
        "widths": list(QUICK_WIDTHS if args.quick else NORMAL_WIDTHS),
        "threshold_fracs": list(QUICK_THRESHOLD_FRACS if args.quick else NORMAL_THRESHOLD_FRACS),
    }
    write_outputs(summaries, output_dir, config)

    print("saved artifacts: {}".format(output_dir), flush=True)
    print()
    print(render_cross_pool_summary(summaries))
    return 0




def _default_output_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS_DIR / stamp


if __name__ == "__main__":
    raise SystemExit(main())
