"""Tests for the Deflated Sharpe Ratio experiment runner."""

import csv
import importlib.util
from pathlib import Path


RUNNER_PATH = Path(__file__).parents[2] / "experiments" / "dump" / "run_dsr.py"
SPEC = importlib.util.spec_from_file_location("run_dsr", RUNNER_PATH)
run_dsr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_dsr)


def _write_hourly_fixture(path: Path, price_start: float = 2_000.0) -> None:
    import pandas as pd

    ts = pd.date_range("2026-01-01T00:00:00Z", "2026-02-10T00:00:00Z", freq="h")
    prices = [price_start * (1.0 + 0.0002 * i + 0.01 * ((i % 24) - 12) / 12.0) for i in range(len(ts))]
    pd.DataFrame({
        "ts": ts,
        "price_close": prices,
        "volume_numeraire": [100_000.0] * len(ts),
        "liquidity_close": [1e21] * len(ts),
    }).to_parquet(path)


def test_cumulative_return_matches_compounding():
    assert run_dsr._cumulative_return([0.1, 0.1]) == \
        __import__("pytest").approx(0.21)
    assert run_dsr._cumulative_return([]) == 0.0


def test_run_pool_dsr_selects_winner_and_reports_dsr(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_hourly_fixture(path)

    row = run_dsr.run_pool_dsr(
        "dai_usdc_001", start="2026-01-01T00:00:00Z", end="2026-02-01T00:00:00Z",
        data_dir=tmp_path, quick=True,
    )

    from clmm_bench.analysis.evaluation import default_reset_grid
    names = {c.name for c in default_reset_grid(quick=True)}
    assert row.selected_config in names
    assert row.result.n_trials == len(names)
    assert 0.0 <= row.result.dsr <= 1.0
    assert row.result.n_obs == 31


def test_cli_writes_dsr_csv(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_hourly_fixture(path)
    output_dir = tmp_path / "out"

    status = run_dsr.main([
        "--pool", "dai_usdc_001",
        "--data-dir", str(tmp_path),
        "--start", "2026-01-01T00:00:00Z",
        "--end", "2026-02-01T00:00:00Z",
        "--quick",
        "--output-dir", str(output_dir),
    ])

    assert status == 0
    assert (output_dir / "dsr.csv").exists()
    with (output_dir / "dsr.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["pool"] == "dai_usdc_001"
    assert 0.0 <= float(rows[0]["deflated_sharpe_ratio"]) <= 1.0
    assert 0.0 <= float(rows[0]["deflated_sharpe_ratio_effective_n"]) <= 1.0
    assert float(rows[0]["effective_n"]) <= float(rows[0]["n_trials"])
    assert {"sharpe_annual_naive", "expected_max_sharpe_daily", "lag1_autocorr",
            "skew", "kurtosis"}.issubset(rows[0])
