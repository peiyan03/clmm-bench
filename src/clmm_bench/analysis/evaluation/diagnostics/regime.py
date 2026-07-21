"""Per-pool regime-conditioned optimal width + Predictable Loss driver.

Labels calendar windows by regime, finds each window's optimal reset width, and
measures the Cartea Predictable Loss against the realised divergence. Includes the
per-pool significance battery (correlations, partial correlation, and the seeded
label-permutation test).
"""

import math
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Callable, List, Optional, Sequence

from .._progress import emit as _emit
from ....data.historical import HistoricalParquetSource
from ....data.pools import get_pool
from ....data._paths import data_path_for_pool
from ....system.engine import SimulationEngine
from ...metrics import (
    corr_pvalue as _corr_pvalue,
    partial_correlation as _partial_correlation,
    pearson,
    pnl_decomposition,
    predictable_loss,
    realized_variance,
)
from ..grid import default_reset_grid
from ..regimes import classify_regimes
from ..selection import evaluate_configs, select_best

#: Fixed seed so the label-permutation test is reproducible.
PERMUTATION_SEED = 20260716
PERMUTATIONS = 5000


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


def _iso_from_epoch(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    start: str = "2023-07-01T00:00:00Z",
    end: str = "2026-06-01T00:00:00Z",
    data_dir: Optional[Path] = None,
    granularity: str = "hour",
    frequency: str = "month",
    quick: bool = False,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    rebalance_gas_cost: float = 0.0,
    progress: Optional[Callable[[str], None]] = None,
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
    for _i, window in enumerate(regimes, start=1):
        _emit(progress, "    window {}/{} {}...".format(_i, len(regimes), window.label))
        window_start, window_end = _iso_from_epoch(window.start), _iso_from_epoch(window.end)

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
