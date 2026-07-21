"""Tests for the PBO / CSCV experiment runner (daily-return design)."""

import csv
import importlib.util
from pathlib import Path

import pytest


RUNNER_PATH = Path(__file__).parents[2] / "experiments" / "dump" / "run_pbo.py"
SPEC = importlib.util.spec_from_file_location("run_pbo", RUNNER_PATH)
run_pbo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_pbo)


def _write_hourly_fixture(path: Path, days: int = 40, price_start: float = 2_000.0) -> None:
    import pandas as pd

    end = "2026-01-{:02d}T00:00:00Z".format(days + 1) if days < 31 else "2026-02-10T00:00:00Z"
    ts = pd.date_range("2026-01-01T00:00:00Z", end, freq="h")
    # A gently trending price with a little wobble so configs are not identical.
    prices = [price_start * (1.0 + 0.0002 * i + 0.01 * ((i % 24) - 12) / 12.0) for i in range(len(ts))]
    pd.DataFrame(
        {
            "ts": ts,
            "price_close": prices,
            "volume_numeraire": [100_000.0] * len(ts),
            "liquidity_close": [1e21] * len(ts),
        }
    ).to_parquet(path)


def test_market_neutral_removes_row_mean():
    matrix = [[1.0, 3.0], [2.0, 2.0], [0.0, 4.0]]
    neutral = run_pbo.market_neutral(matrix)
    assert neutral == [[-1.0, 1.0], [0.0, 0.0], [-2.0, 2.0]]


def test_daily_return_matrix_is_row_aligned(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_hourly_fixture(path)

    matrix, names = run_pbo.daily_return_matrix(
        "dai_usdc_001", start="2026-01-01T00:00:00Z", end="2026-02-01T00:00:00Z",
        data_dir=tmp_path, quick=True,
    )

    from clmm_bench.analysis.evaluation import default_reset_grid
    assert len(names) == len(default_reset_grid(quick=True))
    assert all(len(row) == len(names) for row in matrix)
    assert len(matrix) == 31            # Jan 1..Jan 31 inclusive


def test_run_pool_pbo_returns_all_three_variants(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_hourly_fixture(path)

    result = run_pbo.run_pool_pbo(
        "dai_usdc_001", start="2026-01-01T00:00:00Z", end="2026-02-01T00:00:00Z",
        n_splits=6, data_dir=tmp_path, quick=True,
    )

    assert result.n_obs == 31
    for value in (result.pbo_mean.pbo, result.pbo_sharpe.pbo, result.pbo_sharpe_neutral.pbo):
        assert 0.0 <= value <= 1.0
    assert result.pbo_mean.n_combinations == 20   # C(6, 3)


def test_cli_writes_pbo_outputs(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_hourly_fixture(path)
    output_dir = tmp_path / "out"

    status = run_pbo.main([
        "--pool", "dai_usdc_001",
        "--data-dir", str(tmp_path),
        "--start", "2026-01-01T00:00:00Z",
        "--end", "2026-02-01T00:00:00Z",
        "--n-splits", "6",
        "--quick",
        "--output-dir", str(output_dir),
    ])

    assert status == 0
    assert (output_dir / "pbo.csv").exists()
    assert (output_dir / "pbo_dai_usdc_001_logits.csv").exists()
    with (output_dir / "pbo.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["pool"] == "dai_usdc_001"
    for column in ("pbo_mean", "pbo_sharpe", "pbo_sharpe_neutral"):
        assert 0.0 <= float(rows[0][column]) <= 1.0


def test_n_splits_exceeding_observations_errors(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_hourly_fixture(path)
    with pytest.raises(ValueError):
        run_pbo.run_pool_pbo(
            "dai_usdc_001", start="2026-01-01T00:00:00Z", end="2026-01-05T00:00:00Z",
            n_splits=100, data_dir=tmp_path, quick=True,
        )
