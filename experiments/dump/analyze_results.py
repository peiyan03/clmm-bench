"""Analyze saved evaluation results for ranking stability.

Reads a result bundle produced by ``experiments/run_evaluation.py`` and writes
formal diagnostics that are cheap to recompute without rerunning backtests.
"""

import argparse
from pathlib import Path

from clmm_bench.analysis.metrics import average_ranks, spearman
from clmm_bench.analysis.evaluation.ranking_stability import (
    RankingStabilityRow,
    compute_ranking_stability,
    summarize_by_pool,
)
from clmm_bench.analysis.reporting.bundle import (
    load_fold_grid,
    render_diagnostics,
    write_ranking_stability,
)


DEFAULT_RESULTS_DIR = Path("experiments/results/full_window")


def analyze_results(results_dir: Path) -> tuple[RankingStabilityRow, ...]:
    """Compute and persist ranking stability diagnostics for ``results_dir``."""
    fold_grid = results_dir / "fold_grid_results.csv"
    if not fold_grid.is_file():
        raise FileNotFoundError(
            "{} not found; rerun experiments/run_evaluation.py after fold-grid persistence was added".format(
                fold_grid
            )
        )
    rows = compute_ranking_stability(load_fold_grid(fold_grid))
    summaries = summarize_by_pool(rows)
    write_ranking_stability(results_dir / "ranking_stability.csv", rows)
    (results_dir / "diagnostics.md").write_text(render_diagnostics(summaries), encoding="utf-8")
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rows = analyze_results(args.results_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    summaries = summarize_by_pool(rows)
    print("Ranking stability diagnostics")
    print("results: {}".format(args.results_dir))
    print()
    print(render_diagnostics(summaries))
    return 0




if __name__ == "__main__":
    raise SystemExit(main())
