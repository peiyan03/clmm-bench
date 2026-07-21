"""Bundle serialization: CSV / JSON / Markdown writers for the study diagnostics.

The single place both the CLI runners and the notebook ``StudyResult.write`` persist
a result bundle. CSVs are written with the ``csv`` module (fixed fieldname order),
so the on-disk bytes never depend on a DataFrame renderer.
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence

from ..evaluation.diagnostics.passive_baselines import PoolPassiveBaselines
from ..evaluation.diagnostics.pool_evaluation import PoolEvaluationSummary, _fmt
from ..evaluation.diagnostics.pbo import PoolPBO
from ..evaluation.diagnostics.dsr import PoolDSR
from ..evaluation.diagnostics.regime import WindowRow, pool_significance, summarise
from ..evaluation.diagnostics.ranking import PoolRankingSummary, RankingStabilityRow
from ..metrics import DSRResult  # noqa: F401  (kept for callers importing types here)
from .tables import comparison_table

DAYS_PER_YEAR = 365.0


def _write_json(path: Path, data: Mapping[str, object]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Evaluation bundle (grid + walk-forward)
# --------------------------------------------------------------------------- #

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
        "| fold | selected | train_ret | test_ret | oos_gap | oracle_gap | fixed_reference_gap | rebalances | max_dd |",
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
                _fmt(row.fixed_reference_gap),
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
        "| pool | bars | folds | full_best | avg_oos | avg_train | oos_gap | oracle_gap | fixed_reference_gap | oracle_matches | fixed_ref_losses | avg_rebal | avg_max_dd |",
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
                _fmt(row.avg_fixed_reference_gap),
                row.oracle_match_count,
                row.fixed_reference_underperformance_count,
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
        "avg_fixed_reference_return",
        "avg_fixed_reference_gap",
        "oracle_match_count",
        "fixed_reference_underperformance_count",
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
                "avg_fixed_reference_return": row.avg_fixed_reference_return,
                "avg_fixed_reference_gap": row.avg_fixed_reference_gap,
                "oracle_match_count": row.oracle_match_count,
                "fixed_reference_underperformance_count": row.fixed_reference_underperformance_count,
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
        "fixed_reference_test_return",
        "fixed_reference_gap",
        "selected_equals_oracle",
        "selected_underperforms_fixed_reference",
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
                    "fixed_reference_test_return": row.fixed_reference_test_return,
                    "fixed_reference_gap": row.fixed_reference_gap,
                    "selected_equals_oracle": row.selected_equals_oracle,
                    "selected_underperforms_fixed_reference": row.selected_underperforms_fixed_reference,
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


def write_evaluation_bundle(
    summaries: Sequence[PoolEvaluationSummary], output_dir: Path, config: Mapping[str, object]
) -> None:
    """Persist CSV, JSON, and Markdown artifacts for one evaluation run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", config)
    _write_cross_pool_csv(output_dir / "cross_pool_summary.csv", summaries)
    _write_fold_csv(output_dir / "fold_summary.csv", summaries)
    _write_fold_grid_csv(output_dir / "fold_grid_results.csv", summaries)
    _write_full_sample_grid_csv(output_dir / "full_sample_grid.csv", summaries)
    (output_dir / "report.md").write_text(render_report(summaries, config), encoding="utf-8")


# --------------------------------------------------------------------------- #
# PBO / DSR / regime bundles
# --------------------------------------------------------------------------- #

def write_pbo_bundle(rows: Sequence[PoolPBO], output_dir: Path, config: dict) -> None:
    """Persist pbo.csv (one row per pool) + per-pool mean-CSCV split logits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pbo_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fieldnames = [
        "pool", "n_obs", "n_configs", "n_splits", "n_combinations",
        "pbo_mean", "pbo_sharpe", "pbo_sharpe_neutral",
        "prob_oos_loss", "degradation_slope_sharpe", "n_degenerate_mean",
    ]
    with (output_dir / "pbo.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "pool": row.pool_key,
                "n_obs": row.n_obs,
                "n_configs": row.n_configs,
                "n_splits": row.n_splits,
                "n_combinations": row.pbo_mean.n_combinations,
                "pbo_mean": row.pbo_mean.pbo,
                "pbo_sharpe": row.pbo_sharpe.pbo,
                "pbo_sharpe_neutral": row.pbo_sharpe_neutral.pbo,
                "prob_oos_loss": row.pbo_mean.prob_oos_loss,
                "degradation_slope_sharpe": row.pbo_sharpe.degradation_slope,
                "n_degenerate_mean": row.pbo_mean.n_degenerate,
            })
    for row in rows:
        result = row.pbo_mean
        with (output_dir / "pbo_{}_logits.csv".format(row.pool_key)).open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "logit", "is_performance", "oos_performance"])
            for index, (lam, is_perf, oos_perf) in enumerate(
                zip(result.logits, result.is_performance, result.oos_performance)
            ):
                writer.writerow([index, lam, is_perf, oos_perf])


def write_dsr_bundle(rows: Sequence[PoolDSR], output_dir: Path, config: dict) -> None:
    """Persist dsr.csv (one row per pool)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dsr_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fieldnames = [
        "pool", "sharpe_winner_config", "return_winner_config", "total_return",
        "n_obs", "n_trials", "effective_n",
        "sharpe_daily", "sharpe_annual_naive", "lag1_autocorr",
        "expected_max_sharpe_daily", "deflated_sharpe_ratio",
        "deflated_sharpe_ratio_effective_n", "skew", "kurtosis",
    ]
    with (output_dir / "dsr.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            dsr = row.result
            writer.writerow({
                "pool": row.pool_key,
                "sharpe_winner_config": row.selected_config,
                "return_winner_config": row.return_winner_config,
                "total_return": row.total_return,
                "n_obs": dsr.n_obs,
                "n_trials": dsr.n_trials,
                "effective_n": row.effective_n,
                "sharpe_daily": dsr.sharpe,
                "sharpe_annual_naive": dsr.sharpe * math.sqrt(DAYS_PER_YEAR),
                "lag1_autocorr": row.lag1_autocorr,
                "expected_max_sharpe_daily": dsr.expected_max_sharpe,
                "deflated_sharpe_ratio": dsr.dsr,
                "deflated_sharpe_ratio_effective_n": row.dsr_effective_n,
                "skew": dsr.skew,
                "kurtosis": dsr.kurtosis,
            })


def write_passive_baselines_bundle(
    rows: Sequence[PoolPassiveBaselines], output_dir: Path, config: dict
) -> None:
    """Persist passive_baselines.csv: the passive metric panel, one row per (pool, width)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "passive_baselines_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fieldnames = [
        "pool", "pool_label", "config", "bars",
        "total_return", "fee_income", "impermanent_loss", "capital_efficiency",
        "time_in_range", "out_of_range_time", "rebalance_count", "rebalance_costs",
        "volatility", "sharpe_ratio", "sortino_ratio", "max_drawdown",
        "divergence_loss",
    ]
    with (output_dir / "passive_baselines.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for pool_row in rows:
            for result in pool_row.results:
                writer.writerow({
                    "pool": pool_row.pool_key,
                    "pool_label": pool_row.pool_label,
                    "config": result.name,
                    "bars": result.bars,
                    "total_return": result.total_return,
                    "fee_income": result.fee_income,
                    "impermanent_loss": result.impermanent_loss,
                    "capital_efficiency": result.capital_efficiency,
                    "time_in_range": result.time_in_range,
                    "out_of_range_time": result.out_of_range_time,
                    "rebalance_count": result.rebalance_count,
                    "rebalance_costs": result.rebalance_costs,
                    "volatility": result.volatility,
                    "sharpe_ratio": result.sharpe_ratio,
                    "sortino_ratio": result.sortino_ratio,
                    "max_drawdown": result.max_drawdown,
                    "divergence_loss": result.pnl.divergence_loss,
                })
    (output_dir / "passive_baselines.md").write_text(render_passive_baselines(rows), encoding="utf-8")


def render_passive_baselines(rows: Sequence[PoolPassiveBaselines]) -> str:
    """Render the passive panel as one readable Markdown table per pool."""
    lines = [
        "# Passive baselines",
        "",
        "A position opened once at each width and held for the whole window -- never",
        "rebalanced, so it pays no gas. Reported alongside the searched reset grid as a",
        "reference point, not as a search candidate. Monetary values are in token1 units.",
    ]
    for row in rows:
        lines.extend(["", "## {} ({})".format(row.pool_label, row.pool_key), ""])
        lines.append(comparison_table(row.results))
    return "\n".join(lines) + "\n"


def write_regime_bundle(rows: Sequence[WindowRow], output_dir: Path, config: dict) -> None:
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


# --------------------------------------------------------------------------- #
# Ranking stability (post-processes the evaluation bundle)
# --------------------------------------------------------------------------- #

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
