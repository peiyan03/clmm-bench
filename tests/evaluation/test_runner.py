"""Tests for the unified study entry point.

``run_study`` is the single endpoint every reported result comes through -- the CLI
(``experiments/run_study.py``) and the notebook workflow are both thin skins over it.
These tests drive it on a synthetic Parquet fixture rather than the real pool data, so
they exercise the orchestration (diagnostic selection, matrix reuse, bundle writing)
without depending on the data directory.
"""

import csv
import json

import pytest

from clmm_bench.analysis.evaluation import (
    ALL_DIAGNOSTICS,
    build_diagnostics_vs_gas,
    run_study,
    run_sweep,
)

POOL = "dai_usdc_001"
START = "2026-01-01"
END = "2026-04-01"


def _write_hourly_fixture(path, price_start: float = 1.0) -> None:
    import pandas as pd

    ts = pd.date_range("2026-01-01T00:00:00Z", "2026-04-01T00:00:00Z", freq="h")
    # A gently trending path with an intraday wobble, so configs are not identical
    # and the rank statistics have something to rank.
    prices = [
        price_start * (1.0 + 0.0001 * i + 0.002 * ((i % 24) - 12) / 12.0)
        for i in range(len(ts))
    ]
    pd.DataFrame(
        {
            "ts": ts,
            "price_close": prices,
            "volume_numeraire": [100_000.0] * len(ts),
            "liquidity_close": [1e21] * len(ts),
        }
    ).to_parquet(path)


@pytest.fixture
def data_dir(tmp_path):
    _write_hourly_fixture(tmp_path / f"{POOL}_hour.parquet")
    return tmp_path


def _run(data_dir, **kwargs):
    params = dict(
        pools=(POOL,),
        data_dir=data_dir,
        start=START,
        end=END,
        train_months=1,
        test_months=1,
        quick=True,
        n_splits=4,
    )
    params.update(kwargs)
    return run_study(**params)


def test_run_study_populates_every_diagnostic(data_dir):
    result = _run(data_dir)

    assert [s.pool_key for s in result.evaluation] == [POOL]
    assert [p.pool_key for p in result.pbo] == [POOL]
    assert [d.pool_key for d in result.dsr] == [POOL]
    assert result.ranking
    assert result.regime


def test_diagnostics_argument_selects_a_subset(data_dir):
    result = _run(data_dir, diagnostics=("evaluation",))

    assert result.evaluation
    # The diagnostics that were not asked for stay empty rather than being computed.
    assert not result.pbo
    assert not result.dsr
    assert not result.regime


def test_ranking_pulls_in_the_evaluation_it_post_processes(data_dir):
    # Ranking stability is derived from the walk-forward fold grids, so asking for it
    # alone still runs the evaluation rather than returning empty rows.
    result = _run(data_dir, diagnostics=("ranking",))

    assert result.ranking
    assert result.evaluation
    assert not result.pbo


def test_write_emits_the_bundle_the_thesis_reads(data_dir, tmp_path):
    out = tmp_path / "bundle"
    _run(data_dir).write(out)

    expected = {
        "config.json",
        "cross_pool_summary.csv",
        "fold_summary.csv",
        "fold_grid_results.csv",
        "full_sample_grid.csv",
        "ranking_stability.csv",
        "pbo.csv",
        "dsr.csv",
        "regime_pl.csv",
        "regime_summary.csv",
        "regime_significance.csv",
        "report.md",
        "diagnostics.md",
    }
    assert expected <= {p.name for p in out.iterdir()}

    with (out / "cross_pool_summary.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["pool"] for row in rows] == [POOL]


def test_written_config_records_the_run_parameters(data_dir, tmp_path):
    out = tmp_path / "bundle"
    _run(data_dir, capital_usd=25_000.0).write(out)

    config = json.loads((out / "config.json").read_text())
    assert config["pools"] == [POOL]
    assert config["start"].startswith("2026-01-01")
    assert config["capital_usd"] == 25_000.0


def test_to_frames_exposes_the_same_rows_as_the_csvs(data_dir):
    pd = pytest.importorskip("pandas")
    frames = _run(data_dir).to_frames()

    assert isinstance(frames["dsr"], pd.DataFrame)
    assert list(frames["cross_pool_summary"]["pool"]) == [POOL]


def test_gas_costs_reduce_returns_monotonically(data_dir):
    free = _run(data_dir, gas_frac=0.0)
    costly = _run(data_dir, gas_frac=0.01)

    # Charging for rebalances cannot make a rebalancing strategy earn more. This is the
    # guard that the gas flag is wired through to the engine rather than being a no-op.
    assert costly.evaluation[0].full_sample_best_return <= free.evaluation[0].full_sample_best_return


def test_rebalance_cost_pct_reaches_the_pbo_dsr_matrix(data_dir):
    cheap = _run(data_dir, diagnostics=("dsr",), rebalance_cost_pct=0.0)
    dear = _run(data_dir, diagnostics=("dsr",), rebalance_cost_pct=0.05)

    # The daily-return matrix behind PBO/DSR must be built with the study's
    # proportional cost, so a heavy swap cost has to show up in the winner's
    # cumulative return rather than being silently replaced by the default.
    assert dear.dsr[0].total_return < cheap.dsr[0].total_return


def test_run_sweep_returns_one_study_per_gas_level(data_dir):
    gas_fracs = [0.0, 0.005]
    results = run_sweep(
        gas_fracs,
        pools=(POOL,),
        data_dir=data_dir,
        start=START,
        end=END,
        train_months=1,
        test_months=1,
        quick=True,
        n_splits=4,
        diagnostics=("evaluation", "pbo"),
    )

    assert sorted(results) == gas_fracs
    assert all(r.evaluation for r in results.values())


def test_build_diagnostics_vs_gas_has_one_row_per_pool_and_level(data_dir):
    pytest.importorskip("pandas")
    gas_fracs = [0.0, 0.005]
    results = run_sweep(
        gas_fracs,
        pools=(POOL,),
        data_dir=data_dir,
        start=START,
        end=END,
        train_months=1,
        test_months=1,
        quick=True,
        n_splits=4,
    )

    table = build_diagnostics_vs_gas(results)

    assert len(table) == len(gas_fracs)
    assert sorted(table["gas"]) == gas_fracs
    assert set(table["pool"]) == {POOL}


def test_all_diagnostics_constant_matches_the_documented_set():
    # The CLI advertises this list in --diagnostics help; keep them in step.
    assert ALL_DIAGNOSTICS == ("evaluation", "ranking", "pbo", "dsr", "regime", "passive_baselines")
