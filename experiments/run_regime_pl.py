"""E7 -- Regime-conditioned optimal width + Predictable Loss mechanism.

This is the *explanation* layer of the D-015 audit. It shows, per pool:

1. **The in-sample-optimal range width moves with the volatility regime.** For each
   Theil-Sen-classified calendar window (bull / bear / chop), we search the reset
   grid and record the width that wins in that window. If the winning width differs
   across regimes, then a width chosen in one regime is not the width that would be
   chosen in another -- which is exactly why walk-forward ranking is unstable.

2. **Predictable Loss explains why it moves.** PL ~ -capital * realised_variance /
   (2 * width) (Cartea et al. 2024): in a high-variance window the short-gamma drag
   is larger, so the optimum shifts to a wider, less-concentrated range to cut PL.
   We report predicted PL per window and its correlation with the position's
   *realised* divergence loss -- if they track, the mechanism holds on real data.

Run from the repository root::

    python experiments/run_regime_pl.py --output-dir experiments/results/full_window
"""

import argparse
import csv
import importlib.util
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import List, Optional, Sequence

from clmm_bench import HistoricalParquetSource, SimulationEngine
from clmm_bench.data.pools import POOL_REGISTRY, get_pool
from clmm_bench.evaluation import default_reset_grid, evaluate_configs, select_best
from clmm_bench.evaluation.regimes import classify_regimes
from clmm_bench.metrics import pnl_decomposition, predictable_loss, realized_variance

_RUN_PBO_PATH = Path(__file__).resolve().parent / "run_pbo.py"
_SPEC = importlib.util.spec_from_file_location("run_pbo", _RUN_PBO_PATH)
run_pbo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_pbo)

MAIN_STUDY_POOLS = run_pbo.MAIN_STUDY_POOLS
DEFAULT_START = run_pbo.DEFAULT_START
DEFAULT_END = run_pbo.DEFAULT_END
RESULTS_DIR = run_pbo.REPOSITORY_ROOT / "results" / "regime_pl"


@dataclass(frozen=True)
class WindowRow:
    """One regime window's optimal width and predictable-loss diagnostics."""

    pool_key: str
    start: str
    end: str
    label: str
    n_obs: int
    optimal_width: float
    optimal_config: str
    best_total_return: float
    realized_variance: float
    predicted_pl: float
    divergence_loss: float


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = mean(xs), mean(ys)
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) ** 0.5


def analyse_pool(
    pool_key: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    data_dir: Optional[Path] = None,
    granularity: str = "hour",
    frequency: str = "month",
    quick: bool = False,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
) -> List[WindowRow]:
    """Per regime window: optimal width, predicted PL, and realised divergence."""
    pool_spec = get_pool(pool_key)
    data_path = run_pbo.data_path_for_pool(pool_key, granularity, data_dir)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    liquidity_scale = getattr(pool_spec, "liquidity_scale", 1.0)
    reindex = "hour" if granularity == "hour" else None
    pool = pool_spec.to_pool()
    configs = default_reset_grid(quick)

    def source(window_start=None, window_end=None):
        return HistoricalParquetSource(
            str(data_path), liquidity_scale=liquidity_scale,
            start=window_start, end=window_end, reindex=reindex,
        )

    regimes = classify_regimes(source(start, end).stream(), frequency=frequency)
    rows: List[WindowRow] = []
    for window in regimes:
        window_start, window_end = _iso(window.start), _iso(window.end)

        def window_source(ws=window_start, we=window_end):
            return source(ws, we)

        results = evaluate_configs(
            window_source, configs, pool,
            initial_capital=initial_capital, rebalance_cost_pct=rebalance_cost_pct,
        )
        best = select_best(results, objective="total_return")
        optimal_width = float(best.config.params["width"])

        # Re-run the winning config to get its records for PL + realised divergence.
        records = SimulationEngine(
            window_source(), best.config.make_strategy(), pool,
            initial_capital=initial_capital, rebalance_cost_pct=rebalance_cost_pct,
        ).run()
        rows.append(WindowRow(
            pool_key=pool_key,
            start=window_start,
            end=window_end,
            label=window.label,
            n_obs=best.result.bars,
            optimal_width=optimal_width,
            optimal_config=best.config.name,
            best_total_return=best.result.total_return,
            realized_variance=realized_variance(records),
            predicted_pl=predictable_loss(records, optimal_width, capital=initial_capital),
            divergence_loss=pnl_decomposition(records, initial_capital).divergence_loss,
        ))
    return rows


def summarise(rows: Sequence[WindowRow]) -> List[dict]:
    """Aggregate optimal width and PL by (pool, regime label)."""
    summary: List[dict] = []
    by_pool: dict = {}
    for row in rows:
        by_pool.setdefault(row.pool_key, []).append(row)
    for pool_key, pool_rows in by_pool.items():
        pl = [r.predicted_pl for r in pool_rows]
        div = [r.divergence_loss for r in pool_rows]
        corr = _pearson(pl, div)
        by_label: dict = {}
        for row in pool_rows:
            by_label.setdefault(row.label, []).append(row)
        for label, label_rows in by_label.items():
            widths = [r.optimal_width for r in label_rows]
            summary.append({
                "pool": pool_key,
                "label": label,
                "windows": len(label_rows),
                "mean_optimal_width": mean(widths),
                "median_optimal_width": median(widths),
                "mean_predicted_pl": mean(r.predicted_pl for r in label_rows),
                "mean_divergence_loss": mean(r.divergence_loss for r in label_rows),
                "pl_divergence_corr_pool": corr,
            })
    return summary


def write_outputs(rows: Sequence[WindowRow], output_dir: Path, config: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "regime_pl_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    window_fields = [
        "pool", "start", "end", "label", "n_obs", "optimal_width", "optimal_config",
        "best_total_return", "realized_variance", "predicted_pl", "divergence_loss",
    ]
    with (output_dir / "regime_pl.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=window_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "pool": row.pool_key, "start": row.start, "end": row.end,
                "label": row.label, "n_obs": row.n_obs,
                "optimal_width": row.optimal_width, "optimal_config": row.optimal_config,
                "best_total_return": row.best_total_return,
                "realized_variance": row.realized_variance,
                "predicted_pl": row.predicted_pl, "divergence_loss": row.divergence_loss,
            })
    summary_fields = [
        "pool", "label", "windows", "mean_optimal_width", "median_optimal_width",
        "mean_predicted_pl", "mean_divergence_loss", "pl_divergence_corr_pool",
    ]
    with (output_dir / "regime_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in summarise(rows):
            writer.writerow(row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--granularity", default="hour", choices=["hour", "day"])
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--frequency", default="month", choices=["month", "quarter"])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pools = tuple(args.pool) if args.pool else MAIN_STUDY_POOLS
    data_dir = args.data_dir or run_pbo.default_data_dir()
    output_dir = args.output_dir or (RESULTS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

    print("CLMM-Bench regime-conditioned optimal width + Predictable Loss", flush=True)
    print("results: {}\npools: {}  window: {}\n".format(output_dir, len(pools), args.frequency), flush=True)

    all_rows: List[WindowRow] = []
    try:
        for index, pool_key in enumerate(pools, start=1):
            print("[{}/{}] {} ...".format(index, len(pools), pool_key), flush=True)
            rows = analyse_pool(
                pool_key, start=args.start, end=args.end, data_dir=data_dir,
                granularity=args.granularity, frequency=args.frequency, quick=args.quick,
            )
            all_rows.extend(rows)
            widths_by_label = {}
            for row in rows:
                widths_by_label.setdefault(row.label, []).append(row.optimal_width)
            summary = "  ".join(
                "{}:w~{:.3f}(n={})".format(label, mean(widths), len(widths))
                for label, widths in sorted(widths_by_label.items())
            )
            corr = _pearson([r.predicted_pl for r in rows], [r.divergence_loss for r in rows])
            print("  optimal width by regime -> {}   PL~divergence corr={:.3f}".format(summary, corr), flush=True)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    config = {
        "pools": list(pools), "data_dir": str(data_dir), "granularity": args.granularity,
        "start": args.start, "end": args.end, "frequency": args.frequency, "quick": args.quick,
    }
    write_outputs(all_rows, output_dir, config)
    print("\nsaved artifacts: {}".format(output_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
