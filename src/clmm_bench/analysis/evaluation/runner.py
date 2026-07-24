"""Unified study entry point: run the whole audit in one call.

``run_study`` runs the requested diagnostics for a set of pools at one capital/gas
setting and returns a :class:`StudyResult` (dataclasses + ``to_frames`` +
``write``). ``run_sweep`` repeats it across a gas-ratio ladder (the sensitivity /
stress axis) and ``build_diagnostics_vs_gas`` assembles the cross-diagnostic table.
Designed to be driven from a script or a Jupyter notebook; pass ``progress=print``
to watch it live.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

from ...data._paths import default_data_dir
from ._progress import emit as _emit
from .capital import CapitalResolver
from .diagnostics.passive_baselines import run_pool_passive_baselines
from .diagnostics.dsr import run_pool_dsr
from .diagnostics.pbo import run_pool_pbo
from .diagnostics.pool_evaluation import PoolEvaluationSummary, build_grid, run_pool_evaluation
from .diagnostics.ranking import RankingStabilityRow, compute_ranking_stability, summarize_by_pool
from .diagnostics.regime import analyse_pool
from .selection import daily_return_matrix
from .scope import MAIN_STUDY_POOLS, STUDY_END, STUDY_START

ALL_DIAGNOSTICS = ("evaluation", "ranking", "pbo", "dsr", "regime", "passive_baselines")


def _ranking_from_summaries(
    summaries: Sequence[PoolEvaluationSummary],
) -> tuple[RankingStabilityRow, ...]:
    """Compute ranking stability directly from the in-memory fold-grid results.

    Equivalent to reading ``fold_grid_results.csv`` back (float<->str round-trips
    are exact), but skips the CSV round-trip.
    """
    grouped: dict = {}
    for summary in summaries:
        for row in summary.fold_grid_results:
            grouped.setdefault((summary.pool_key, row.fold), []).append({
                "pool": summary.pool_key,
                "fold": row.fold,
                "config": row.config_name,
                "train_return": row.train_return,
                "test_return": row.test_return,
                "train_start": row.train_start,
                "train_end": row.train_end,
                "test_start": row.test_start,
                "test_end": row.test_end,
            })
    if not grouped:
        return ()
    return compute_ranking_stability(grouped)


@dataclass(frozen=True)
class StudyResult:
    """Everything one study run produced, plus notebook/serialization helpers."""

    evaluation: tuple
    ranking: tuple
    pbo: tuple
    dsr: tuple
    regime: tuple
    passive_baselines: tuple
    config: dict

    def to_frames(self) -> dict:
        """Return a dict of pandas DataFrames keyed by artifact name (lazy pandas)."""
        import pandas as pd

        frames: dict = {}
        if self.evaluation:
            frames["cross_pool_summary"] = pd.DataFrame([{
                "pool": s.pool_key,
                "bars": s.bars,
                "folds": len(s.folds),
                "full_sample_best": s.full_sample_best_name,
                "avg_train_return": s.avg_train_return,
                "avg_oos_return": s.avg_oos_return,
                "avg_oos_gap": s.avg_oos_gap,
                "avg_oracle_return": s.avg_oracle_return,
                "avg_oracle_gap": s.avg_oracle_gap,
                "avg_fixed_reference_gap": s.avg_fixed_reference_gap,
                "oracle_match_count": s.oracle_match_count,
                "avg_rebalance_count": s.avg_rebalance_count,
                "avg_max_drawdown": s.avg_max_drawdown,
            } for s in self.evaluation])
            frames["fold_summary"] = pd.DataFrame([{
                "pool": s.pool_key, "fold": f.fold, "selected_config": f.selected_name,
                "train_return": f.train_return, "test_return": f.test_return,
                "oos_gap": f.oos_gap, "oracle_gap": f.oracle_gap, "fixed_reference_gap": f.fixed_reference_gap,
                "rebalance_count": f.rebalance_count, "max_drawdown": f.max_drawdown,
            } for s in self.evaluation for f in s.folds])
        if self.ranking:
            frames["ranking_stability"] = pd.DataFrame([r.__dict__ for r in self.ranking])
        if self.pbo:
            frames["pbo"] = pd.DataFrame([{
                "pool": r.pool_key, "n_obs": r.n_obs, "n_configs": r.n_configs,
                "pbo_mean": r.pbo_mean.pbo, "pbo_sharpe": r.pbo_sharpe.pbo,
                "pbo_sharpe_neutral": r.pbo_sharpe_neutral.pbo,
            } for r in self.pbo])
        if self.dsr:
            frames["dsr"] = pd.DataFrame([{
                "pool": r.pool_key, "sharpe_winner_config": r.selected_config,
                "total_return": r.total_return, "effective_n": r.effective_n,
                "sharpe_daily": r.result.sharpe,
                "expected_max_sharpe_daily": r.result.expected_max_sharpe,
                "deflated_sharpe_ratio": r.result.dsr,
                "deflated_sharpe_ratio_effective_n": r.dsr_effective_n,
                "lag1_autocorr": r.lag1_autocorr,
            } for r in self.dsr])
        if self.regime:
            frames["regime_pl"] = pd.DataFrame([r.__dict__ for r in self.regime])
        if self.passive_baselines:
            frames["passive_baselines"] = pd.DataFrame([{
                "pool": p.pool_key, "config": r.name, "bars": r.bars,
                "total_return": r.total_return, "fee_income": r.fee_income,
                "impermanent_loss": r.impermanent_loss,
                "capital_efficiency": r.capital_efficiency,
                "time_in_range": r.time_in_range,
                "rebalance_count": r.rebalance_count,
                "sharpe_ratio": r.sharpe_ratio, "max_drawdown": r.max_drawdown,
            } for p in self.passive_baselines for r in p.results])
        return frames

    def write(self, output_dir) -> Path:
        """Persist the full bundle (CSV / JSON / Markdown) via reporting.bundle."""
        from ..reporting import bundle

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if self.evaluation:
            bundle.write_evaluation_bundle(self.evaluation, output_dir, self.config)
        if self.ranking:
            bundle.write_ranking_stability(output_dir / "ranking_stability.csv", self.ranking)
            (output_dir / "diagnostics.md").write_text(
                bundle.render_diagnostics(summarize_by_pool(self.ranking)), encoding="utf-8"
            )
        if self.pbo:
            bundle.write_pbo_bundle(self.pbo, output_dir, self.config)
        if self.dsr:
            bundle.write_dsr_bundle(self.dsr, output_dir, self.config)
        if self.regime:
            bundle.write_regime_bundle(self.regime, output_dir, self.config)
        if self.passive_baselines:
            bundle.write_passive_baselines_bundle(self.passive_baselines, output_dir, self.config)
        return output_dir


def run_study(
    pools: Sequence[str] = MAIN_STUDY_POOLS,
    *,
    diagnostics: Sequence[str] = ALL_DIAGNOSTICS,
    data_dir: Optional[Path] = None,
    start: str = STUDY_START,
    end: str = STUDY_END,
    granularity: str = "hour",
    quick: bool = False,
    capital_usd: float = 10_000.0,
    gas_frac: float = 0.0,
    capital: Optional[float] = None,
    rebalance_gas_cost: Optional[float] = None,
    n_splits: int = 16,
    frequency: str = "month",
    train_months: int = 6,
    test_months: int = 3,
    step_months: int = 1,
    rebalance_cost_pct: float = 0.0005,
    objective: str = "total_return",
    progress: Optional[Callable[[str], None]] = None,
) -> StudyResult:
    """Run the requested diagnostics across ``pools`` at one capital/gas setting."""
    pools = tuple(pools)
    want = set(diagnostics)
    if data_dir is None:
        data_dir = default_data_dir()
    resolver = CapitalResolver.from_values(
        capital_usd=capital_usd, gas_frac=gas_frac,
        capital=capital, rebalance_gas_cost=rebalance_gas_cost,
        start=start, end=end, data_dir=data_dir, granularity=granularity,
    )

    evaluation, pbo, dsr, regime, passive_baselines, per_pool_capital = [], [], [], [], [], []
    for index, pool in enumerate(pools, start=1):
        cap = resolver.resolve(pool)
        per_pool_capital.append(cap.as_config())
        _emit(progress, "[{}/{}] {}".format(index, len(pools), pool))
        _emit(progress, "  capital={:.6g} {}  gas={:.6g} {}".format(
            cap.initial_capital, cap.numeraire, cap.rebalance_gas_cost, cap.numeraire))

        if want & {"evaluation", "ranking"}:
            evaluation.append(run_pool_evaluation(
                pool, data_dir=data_dir, granularity=granularity, start=start, end=end,
                train_months=train_months, test_months=test_months, step_months=step_months,
                initial_capital=cap.initial_capital, rebalance_cost_pct=rebalance_cost_pct,
                rebalance_gas_cost=cap.rebalance_gas_cost, objective=objective, quick=quick,
                progress=progress,
            ))
        if want & {"pbo", "dsr"}:
            _emit(progress, "  building daily return matrix...")
            matrix, names = daily_return_matrix(
                pool, start=start, end=end, data_dir=data_dir, granularity=granularity,
                quick=quick, initial_capital=cap.initial_capital,
                rebalance_cost_pct=rebalance_cost_pct,
                rebalance_gas_cost=cap.rebalance_gas_cost,
            )
            if "pbo" in want:
                pbo.append(run_pool_pbo(pool, n_splits=n_splits, matrix=matrix, config_names=names))
            if "dsr" in want:
                dsr.append(run_pool_dsr(pool, matrix=matrix, config_names=names))
        if "passive_baselines" in want:
            passive_baselines.append(run_pool_passive_baselines(
                pool, start=start, end=end, data_dir=data_dir, granularity=granularity,
                initial_capital=cap.initial_capital, rebalance_cost_pct=rebalance_cost_pct,
                rebalance_gas_cost=cap.rebalance_gas_cost, progress=progress,
            ))
        if "regime" in want:
            regime.extend(analyse_pool(
                pool, start=start, end=end, data_dir=data_dir, granularity=granularity,
                frequency=frequency, quick=quick, initial_capital=cap.initial_capital,
                rebalance_cost_pct=rebalance_cost_pct, rebalance_gas_cost=cap.rebalance_gas_cost,
                progress=progress,
            ))

    ranking = _ranking_from_summaries(evaluation) if "ranking" in want else ()
    config = {
        "pools": list(pools),
        "data_dir": str(data_dir) if data_dir is not None else None,
        "start": start, "end": end, "granularity": granularity,
        "train_months": train_months, "test_months": test_months, "step_months": step_months,
        "grid_size": len(build_grid(quick)), "objective": objective,
        "capital_usd": capital_usd, "gas_frac": gas_frac,
        "capital_override": capital, "gas_override": rebalance_gas_cost,
        "rebalance_cost_pct": rebalance_cost_pct, "quick": quick,
        "n_splits": n_splits, "frequency": frequency,
        "per_pool_capital": per_pool_capital,
    }
    return StudyResult(
        evaluation=tuple(evaluation), ranking=tuple(ranking),
        pbo=tuple(pbo), dsr=tuple(dsr), regime=tuple(regime),
        passive_baselines=tuple(passive_baselines), config=config,
    )


def run_sweep(
    gas_fracs: Sequence[float],
    pools: Sequence[str] = MAIN_STUDY_POOLS,
    *,
    progress: Optional[Callable[[str], None]] = None,
    **kwargs,
) -> dict:
    """Run the full study at each gas ratio; return ``{gas_frac: StudyResult}``."""
    results = {}
    for gas in gas_fracs:
        _emit(progress, "=== gas_frac={} ===".format(gas))
        results[gas] = run_study(pools, gas_frac=gas, progress=progress, **kwargs)
    return results


def build_diagnostics_vs_gas(results_by_gas: Mapping[float, StudyResult]):
    """Assemble the cross-diagnostic-by-gas summary table as a DataFrame."""
    import pandas as pd

    rows = []
    for gas, res in sorted(results_by_gas.items()):
        pbo_by = {r.pool_key: r for r in res.pbo}
        dsr_by = {r.pool_key: r for r in res.dsr}
        rank_by = {r.pool: r for r in summarize_by_pool(res.ranking)} if res.ranking else {}
        for summary in res.evaluation:
            pool = summary.pool_key
            p, d, rk = pbo_by.get(pool), dsr_by.get(pool), rank_by.get(pool)
            rows.append({
                "pool": pool,
                "gas": gas,
                "train_return": summary.avg_train_return,
                "oos_return": summary.avg_oos_return,
                "train_test_gap": summary.avg_oos_gap,
                "oracle_oos_return": summary.avg_oracle_return,
                "oracle_gap": summary.avg_oracle_gap,
                "oracle_match": summary.oracle_match_count,
                "spearman": rk.mean_spearman if rk else None,
                "pbo_mean": p.pbo_mean.pbo if p else None,
                "dsr": d.result.dsr if d else None,
                "dsr_winner_sharpe_daily": d.result.sharpe if d else None,
                "dsr_expected_max_sharpe_daily": d.result.expected_max_sharpe if d else None,
                "avg_rebalances": summary.avg_rebalance_count,
            })
    return pd.DataFrame(rows)
