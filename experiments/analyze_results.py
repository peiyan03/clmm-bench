"""Analyze saved evaluation results for ranking stability.

Reads a result bundle produced by ``experiments/run_evaluation.py`` and writes
formal diagnostics that are cheap to recompute without rerunning backtests.
"""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Mapping, Sequence


DEFAULT_RESULTS_DIR = Path("experiments/results/full_window")


@dataclass(frozen=True)
class RankingStabilityRow:
    """Spearman ranking stability for one pool/fold."""

    pool: str
    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    spearman: float
    selected_config: str
    oracle_config: str
    configs: int
    degenerate: bool


@dataclass(frozen=True)
class PoolRankingSummary:
    """Aggregate ranking stability for one pool."""

    pool: str
    folds: int
    mean_spearman: float
    median_spearman: float
    min_spearman: float
    max_spearman: float
    worst_fold: int
    best_fold: int
    degenerate_folds: int


def average_ranks(values: Sequence[float], higher_is_better: bool = True) -> list[float]:
    """Return average ranks for ``values``; rank 1 is best."""
    sign = -1 if higher_is_better else 1
    ordered = sorted(enumerate(values), key=lambda item: (sign * item[1], item[0]))
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        value = ordered[index][1]
        while end < len(ordered) and ordered[end][1] == value:
            end += 1
        avg_rank = (index + 1 + end) / 2
        for original_index, _value in ordered[index:end]:
            ranks[original_index] = avg_rank
        index = end
    return ranks


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Return Pearson correlation, or 0 for degenerate vectors."""
    if len(xs) != len(ys):
        raise ValueError("vectors must have equal length")
    if not xs:
        raise ValueError("vectors must not be empty")
    x_mean = mean(xs)
    y_mean = mean(ys)
    x_diff = [x - x_mean for x in xs]
    y_diff = [y - y_mean for y in ys]
    x_var = sum(x * x for x in x_diff)
    y_var = sum(y * y for y in y_diff)
    if x_var == 0 or y_var == 0:
        return 0.0
    return sum(x * y for x, y in zip(x_diff, y_diff)) / (x_var * y_var) ** 0.5


def spearman(xs: Sequence[float], ys: Sequence[float], higher_is_better: bool = True) -> float:
    """Return Spearman rank correlation using average ranks for ties."""
    return pearson(
        average_ranks(xs, higher_is_better=higher_is_better),
        average_ranks(ys, higher_is_better=higher_is_better),
    )


def load_fold_grid(path: Path) -> dict[tuple[str, int], list[Mapping[str, str]]]:
    """Load fold-grid rows grouped by ``(pool, fold)``."""
    grouped: dict[tuple[str, int], list[Mapping[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"pool", "fold", "config", "train_return", "test_return"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError("missing fold_grid_results columns: {}".format(", ".join(sorted(missing))))
        for row in reader:
            grouped[(row["pool"], int(row["fold"]))].append(row)
    if not grouped:
        raise ValueError("fold_grid_results.csv has no rows")
    return dict(grouped)


def compute_ranking_stability(
    grouped_rows: Mapping[tuple[str, int], Sequence[Mapping[str, str]]],
) -> tuple[RankingStabilityRow, ...]:
    """Compute train/test ranking stability for every pool/fold."""
    out = []
    for (pool, fold), rows in sorted(grouped_rows.items()):
        ordered = sorted(rows, key=lambda row: row["config"])
        train_returns = [float(row["train_return"]) for row in ordered]
        test_returns = [float(row["test_return"]) for row in ordered]
        rho = spearman(train_returns, test_returns)
        selected = max(rows, key=lambda row: float(row["train_return"]))
        oracle = max(rows, key=lambda row: float(row["test_return"]))
        out.append(
            RankingStabilityRow(
                pool=pool,
                fold=fold,
                train_start=ordered[0].get("train_start", ""),
                train_end=ordered[0].get("train_end", ""),
                test_start=ordered[0].get("test_start", ""),
                test_end=ordered[0].get("test_end", ""),
                spearman=rho,
                selected_config=selected["config"],
                oracle_config=oracle["config"],
                configs=len(ordered),
                degenerate=_is_constant(train_returns) or _is_constant(test_returns),
            )
        )
    return tuple(out)


def summarize_by_pool(rows: Sequence[RankingStabilityRow]) -> tuple[PoolRankingSummary, ...]:
    """Aggregate ranking-stability rows per pool."""
    grouped: dict[str, list[RankingStabilityRow]] = defaultdict(list)
    for row in rows:
        grouped[row.pool].append(row)
    summaries = []
    for pool, pool_rows in sorted(grouped.items()):
        # A degenerate fold (constant train- or test-returns across the grid) has
        # a mathematically undefined Spearman that we store as 0.0; averaging that
        # in would drag the reported stability toward 0, hitting exactly the
        # low-volatility pools where ties are most likely. Aggregate over the
        # non-degenerate folds only, and fall back to all folds if every one is
        # degenerate (so mean() never sees an empty sequence).
        basis = [row for row in pool_rows if not row.degenerate] or pool_rows
        worst = min(basis, key=lambda row: row.spearman)
        best = max(basis, key=lambda row: row.spearman)
        values = [row.spearman for row in basis]
        summaries.append(
            PoolRankingSummary(
                pool=pool,
                folds=len(pool_rows),
                mean_spearman=mean(values),
                median_spearman=median(values),
                min_spearman=worst.spearman,
                max_spearman=best.spearman,
                worst_fold=worst.fold,
                best_fold=best.fold,
                degenerate_folds=sum(row.degenerate for row in pool_rows),
            )
        )
    return tuple(summaries)


def write_ranking_stability(path: Path, rows: Sequence[RankingStabilityRow]) -> None:
    """Write per-fold ranking stability CSV."""
    fieldnames = [
        "pool",
        "fold",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
        "spearman",
        "selected_config",
        "oracle_config",
        "configs",
        "degenerate",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def render_diagnostics(summaries: Sequence[PoolRankingSummary]) -> str:
    """Render Markdown ranking-stability diagnostics."""
    lines = [
        "# Ranking stability diagnostics",
        "",
        "| pool | folds | mean_spearman | median_spearman | min | max | worst_fold | best_fold | degenerate_folds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row.pool,
                row.folds,
                _fmt(row.mean_spearman),
                _fmt(row.median_spearman),
                _fmt(row.min_spearman),
                _fmt(row.max_spearman),
                row.worst_fold,
                row.best_fold,
                row.degenerate_folds,
            )
        )
    lines.extend([
        "",
        "Interpretation: Spearman near 1 means in-sample config ranking is similar to "
        "test ranking; near 0 means weak ranking transfer; negative means the "
        "ranking reverses out-of-sample.",
        "",
        "`mean_spearman`/`median_spearman`/`min`/`max` are computed over the "
        "non-degenerate folds only; `degenerate_folds` counts folds whose "
        "train- or test-return vector was constant across the grid (undefined "
        "Spearman, excluded from the aggregates).",
    ])
    return "\n".join(lines)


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


def _is_constant(values: Sequence[float]) -> bool:
    return len(set(values)) <= 1


def _fmt(value: float) -> str:
    return "{:.4f}".format(value)


if __name__ == "__main__":
    raise SystemExit(main())
