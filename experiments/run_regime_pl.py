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
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist, mean, median
from typing import List, Optional, Sequence

#: Fixed seed so the label-permutation test is reproducible.
PERMUTATION_SEED = 20260716
PERMUTATIONS = 5000

from clmm_bench import HistoricalParquetSource, SimulationEngine
from clmm_bench.data.pools import POOL_REGISTRY, get_pool
from clmm_bench.data._paths import REPO_ROOT, default_data_dir, data_path_for_pool
from clmm_bench.analysis.evaluation import (
    MAIN_STUDY_POOLS,
    STUDY_END,
    STUDY_START,
    default_reset_grid,
    evaluate_configs,
    select_best,
)
from clmm_bench.analysis.evaluation.capital import add_capital_args, resolver_from_args
from clmm_bench.analysis.evaluation.regimes import classify_regimes
from clmm_bench.analysis.metrics import pearson, pnl_decomposition, predictable_loss, realized_variance

DEFAULT_START = STUDY_START
DEFAULT_END = STUDY_END
RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "regime_pl"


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


def _corr_pvalue(r: float, n: int) -> float:
    """Two-sided p-value for a Pearson r via the Fisher z-transform."""
    if n < 4 or abs(r) >= 1.0:
        return float("nan")
    z = math.atanh(r) * math.sqrt(n - 3)
    return 2.0 * (1.0 - NormalDist().cdf(abs(z)))


def _partial_correlation(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> float:
    """Partial correlation of x and y controlling for z.

    Tests whether predicted PL explains realised divergence *beyond* the shared
    realised-variance factor -- i.e. whether the ``1/width`` weighting adds signal
    rather than PL and divergence both trivially tracking the same variance.
    """
    rxy, rxz, ryz = pearson(x, y), pearson(x, z), pearson(y, z)
    # Clamp at 0: near-perfect collinearity makes (1 - r^2) a tiny negative under
    # float rounding, which would make the sqrt raise. denom == 0 -> undefined -> 0.
    denom = math.sqrt(max(0.0, (1.0 - rxz ** 2) * (1.0 - ryz ** 2)))
    if denom == 0.0:
        return 0.0
    return (rxy - rxz * ryz) / denom


def _between_label_dispersion(labels: Sequence[str], values: Sequence[float]) -> float:
    """Weighted variance of per-label means around the overall mean."""
    groups: dict = {}
    for label, value in zip(labels, values):
        groups.setdefault(label, []).append(value)
    overall = mean(values)
    return sum(len(v) * (mean(v) - overall) ** 2 for v in groups.values()) / len(values)


def _permutation_pvalue(labels: Sequence[str], values: Sequence[float]) -> float:
    """Permutation p: is the width spread across regimes bigger than chance?

    Shuffles the regime labels and compares the observed between-label dispersion
    of the optimal width to the null. A small p means the width genuinely moves
    with the regime rather than being argmax noise.
    """
    if len(set(labels)) < 2 or len(values) < 3:
        return float("nan")
    observed = _between_label_dispersion(labels, values)
    rng = random.Random(PERMUTATION_SEED)
    shuffled = list(labels)
    hits = 0
    for _ in range(PERMUTATIONS):
        rng.shuffle(shuffled)
        if _between_label_dispersion(shuffled, values) >= observed - 1e-15:
            hits += 1
    return (hits + 1) / (PERMUTATIONS + 1)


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
    rebalance_gas_cost: float = 0.0,
) -> List[WindowRow]:
    """Per regime window: optimal width, predicted PL, and realised divergence."""
    pool_spec = get_pool(pool_key)
    data_path = data_path_for_pool(pool_key, granularity, data_dir)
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
            rebalance_gas_cost=rebalance_gas_cost,
        )
        best = select_best(results, objective="total_return")
        optimal_width = float(best.config.params["width"])

        # Re-run the winning config to get its records for PL + realised divergence.
        records = SimulationEngine(
            window_source(), best.config.make_strategy(), pool,
            initial_capital=initial_capital, rebalance_cost_pct=rebalance_cost_pct,
            rebalance_gas_cost=rebalance_gas_cost,
        ).run()
        rows.append(WindowRow(
            pool_key=pool_key,
            start=window_start,
            end=window_end,
            label=window.label,
            n_obs=len(records),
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
        corr = pearson(pl, div)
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


def pool_significance(rows: Sequence[WindowRow]) -> List[dict]:
    """Per-pool significance tests for the PL and width-vs-regime claims."""
    out: List[dict] = []
    by_pool: dict = {}
    for row in rows:
        by_pool.setdefault(row.pool_key, []).append(row)
    for pool_key, pool_rows in by_pool.items():
        n = len(pool_rows)
        pl = [r.predicted_pl for r in pool_rows]
        div = [r.divergence_loss for r in pool_rows]
        widths = [r.optimal_width for r in pool_rows]
        labels = [r.label for r in pool_rows]
        rv = [r.realized_variance for r in pool_rows]
        log_rv = [math.log(v) if v > 0 else float("-inf") for v in rv]
        finite = [i for i, v in enumerate(log_rv) if math.isfinite(v)]
        w_fin = [widths[i] for i in finite]
        lrv_fin = [log_rv[i] for i in finite]

        pl_div_r = pearson(pl, div)
        width_lrv_r = pearson(w_fin, lrv_fin) if len(finite) >= 2 else 0.0
        out.append({
            "pool": pool_key,
            "n_windows": n,
            "pl_div_corr": pl_div_r,
            "pl_div_corr_p": _corr_pvalue(pl_div_r, n),
            "pl_div_partial_corr_given_rv": _partial_correlation(pl, div, rv),
            "width_logrv_corr": width_lrv_r,
            "width_logrv_corr_p": _corr_pvalue(width_lrv_r, len(finite)),
            "width_regime_perm_p": _permutation_pvalue(labels, widths),
        })
    return out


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
    significance = pool_significance(rows)
    if significance:
        with (output_dir / "regime_significance.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(significance[0].keys()))
            writer.writeheader()
            for row in significance:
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
    add_capital_args(parser)
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pools = tuple(args.pool) if args.pool else MAIN_STUDY_POOLS
    data_dir = args.data_dir or default_data_dir()
    output_dir = args.output_dir or (RESULTS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

    print("CLMM-Bench regime-conditioned optimal width + Predictable Loss", flush=True)
    print("results: {}\npools: {}  window: {}\n".format(output_dir, len(pools), args.frequency), flush=True)

    resolver = resolver_from_args(args, data_dir)
    per_pool_capital = []
    all_rows: List[WindowRow] = []
    try:
        for index, pool_key in enumerate(pools, start=1):
            print("[{}/{}] {} ...".format(index, len(pools), pool_key), flush=True)
            cap = resolver.resolve(pool_key)
            per_pool_capital.append(cap.as_config())
            print("  capital={:.6g} {}  gas={:.6g} {}".format(
                cap.initial_capital, cap.numeraire, cap.rebalance_gas_cost, cap.numeraire), flush=True)
            rows = analyse_pool(
                pool_key, start=args.start, end=args.end, data_dir=data_dir,
                granularity=args.granularity, frequency=args.frequency, quick=args.quick,
                initial_capital=cap.initial_capital,
                rebalance_gas_cost=cap.rebalance_gas_cost,
            )
            all_rows.extend(rows)
            widths_by_label = {}
            for row in rows:
                widths_by_label.setdefault(row.label, []).append(row.optimal_width)
            summary = "  ".join(
                "{}:w~{:.3f}(n={})".format(label, mean(widths), len(widths))
                for label, widths in sorted(widths_by_label.items())
            )
            sig = pool_significance(rows)[0]
            print("  optimal width by regime -> {}".format(summary), flush=True)
            print("    width~regime perm p={:.3f}  width~log(RV) r={:+.2f} (p={:.3f})  "
                  "PL~div r={:+.2f} (p={:.3f}, partial|RV={:+.2f})".format(
                      sig["width_regime_perm_p"], sig["width_logrv_corr"],
                      sig["width_logrv_corr_p"], sig["pl_div_corr"],
                      sig["pl_div_corr_p"], sig["pl_div_partial_corr_given_rv"]), flush=True)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    config = {
        "pools": list(pools), "data_dir": str(data_dir), "granularity": args.granularity,
        "start": args.start, "end": args.end, "frequency": args.frequency, "quick": args.quick,
        "capital_usd": args.capital_usd, "gas_frac": args.gas_frac,
        "capital_override": args.capital, "gas_override": args.rebalance_gas_cost,
        "per_pool_capital": per_pool_capital,
    }
    write_outputs(all_rows, output_dir, config)
    print("\nsaved artifacts: {}".format(output_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
