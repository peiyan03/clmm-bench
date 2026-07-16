"""Tests for the regime-conditioned optimal-width + Predictable Loss runner."""

import csv
import importlib.util
from pathlib import Path


RUNNER_PATH = Path(__file__).parents[2] / "experiments" / "run_regime_pl.py"
SPEC = importlib.util.spec_from_file_location("run_regime_pl", RUNNER_PATH)
run_regime_pl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_regime_pl)


def _write_trending_fixture(path: Path, price_start: float = 2_000.0) -> None:
    import pandas as pd

    # Two clear months so the Theil-Sen classifier yields >= 1 window per month.
    ts = pd.date_range("2026-01-01T00:00:00Z", "2026-03-01T00:00:00Z", freq="h")
    prices = [price_start * (1.0 + 0.0005 * i + 0.01 * ((i % 24) - 12) / 12.0) for i in range(len(ts))]
    pd.DataFrame({
        "ts": ts,
        "price_close": prices,
        "volume_numeraire": [100_000.0] * len(ts),
        "liquidity_close": [1e21] * len(ts),
    }).to_parquet(path)


def test_pearson_edge_cases():
    assert run_regime_pl._pearson([1.0], [1.0]) == 0.0
    assert run_regime_pl._pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == \
        __import__("pytest").approx(1.0)


def test_analyse_pool_reports_regime_windows(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_trending_fixture(path)

    rows = run_regime_pl.analyse_pool(
        "dai_usdc_001", start="2026-01-01T00:00:00Z", end="2026-03-01T00:00:00Z",
        data_dir=tmp_path, quick=True,
    )

    from clmm_bench.evaluation import default_reset_grid
    widths = {c.params["width"] for c in default_reset_grid(quick=True)}
    assert len(rows) >= 1
    for row in rows:
        assert row.label in {"bull", "bear", "chop"}
        assert row.optimal_width in widths
        assert row.predicted_pl <= 0.0


def test_summarise_aggregates_by_pool_and_label(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_trending_fixture(path)
    rows = run_regime_pl.analyse_pool(
        "dai_usdc_001", start="2026-01-01T00:00:00Z", end="2026-03-01T00:00:00Z",
        data_dir=tmp_path, quick=True,
    )
    summary = run_regime_pl.summarise(rows)
    assert summary
    assert {"pool", "label", "mean_optimal_width", "mean_predicted_pl",
            "pl_divergence_corr_pool"}.issubset(summary[0])


def test_cli_writes_regime_outputs(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_trending_fixture(path)
    output_dir = tmp_path / "out"

    status = run_regime_pl.main([
        "--pool", "dai_usdc_001",
        "--data-dir", str(tmp_path),
        "--start", "2026-01-01T00:00:00Z",
        "--end", "2026-03-01T00:00:00Z",
        "--quick",
        "--output-dir", str(output_dir),
    ])

    assert status == 0
    assert (output_dir / "regime_pl.csv").exists()
    assert (output_dir / "regime_summary.csv").exists()
    assert (output_dir / "regime_significance.csv").exists()
    with (output_dir / "regime_pl.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert {"pool", "label", "optimal_width", "predicted_pl", "divergence_loss"}.issubset(rows[0])
    with (output_dir / "regime_significance.csv").open(newline="") as handle:
        sig = list(csv.DictReader(handle))
    assert {"pool", "n_windows", "pl_div_corr", "pl_div_partial_corr_given_rv",
            "width_regime_perm_p"}.issubset(sig[0])
