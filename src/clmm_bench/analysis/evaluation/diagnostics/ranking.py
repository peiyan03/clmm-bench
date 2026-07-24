"""Ranking stability: Spearman correlation between the training and test
configuration rankings, summarised per pool."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, median
from typing import Mapping, Sequence

from ...metrics import spearman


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


def _is_constant(values: Sequence[float]) -> bool:
    return len(set(values)) <= 1
