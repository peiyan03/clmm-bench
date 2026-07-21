"""Tests for the all-pool evaluation runner."""

import csv
import importlib.util
import json
from pathlib import Path


RUNNER_PATH = Path(__file__).parents[2] / "experiments" / "dump" / "run_evaluation.py"
SPEC = importlib.util.spec_from_file_location("run_evaluation", RUNNER_PATH)
run_evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_evaluation)


def _write_hourly_fixture(path: Path, price_start: float = 1.0) -> None:
    import pandas as pd

    ts = pd.date_range("2026-01-01T00:00:00Z", "2026-04-01T00:00:00Z", freq="h")
    prices = [price_start * (1.0 + 0.0001 * i) for i in range(len(ts))]
    pd.DataFrame(
        {
            "ts": ts,
            "price_close": prices,
            "volume_numeraire": [100_000.0] * len(ts),
            "liquidity_close": [1e21] * len(ts),
        }
    ).to_parquet(path)


def test_data_path_for_pool_uses_requested_directory(tmp_path):
    path = run_evaluation.data_path_for_pool("dai_usdc_001", data_dir=tmp_path)

    assert path == tmp_path / "dai_usdc_001_hour.parquet"


def test_default_pools_excludes_sparse_pool_unless_requested():
    assert "usdc_weth_001" not in run_evaluation.default_pools()
    assert "usdc_weth_001" in run_evaluation.default_pools(include_sparse=True)


def test_run_pool_evaluation_returns_summary(tmp_path):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    _write_hourly_fixture(path)

    summary = run_evaluation.run_pool_evaluation(
        "dai_usdc_001",
        data_dir=tmp_path,
        start="2026-01-01",
        end="2026-04-01",
        train_months=1,
        test_months=1,
        quick=True,
    )

    assert summary.pool_key == "dai_usdc_001"
    assert summary.bars == 2160
    assert len(summary.folds) == 2
    assert summary.full_sample_best_name.startswith("reset_")
    assert summary.folds[0].oos_gap == summary.folds[0].test_return - summary.folds[0].train_return
    assert summary.folds[0].oracle_gap == summary.folds[0].test_return - summary.folds[0].oracle_test_return
    assert summary.folds[0].baseline_gap == summary.folds[0].test_return - summary.folds[0].baseline_test_return


def test_cli_quick_run_writes_outputs(tmp_path, capsys):
    path = tmp_path / "dai_usdc_001_hour.parquet"
    output_dir = tmp_path / "results"
    _write_hourly_fixture(path)

    status = run_evaluation.main([
        "--pool",
        "dai_usdc_001",
        "--data-dir",
        str(tmp_path),
        "--quick",
        "--start",
        "2026-01-01",
        "--end",
        "2026-04-01",
        "--output-dir",
        str(output_dir),
    ])

    captured = capsys.readouterr()
    assert status == 0
    assert "CLMM-Bench all-pool evaluation" in captured.out
    assert str(output_dir) in captured.out
    assert "[1/1] dai_usdc_001" in captured.out
    assert "full-sample grid:" in captured.out
    assert "fold 1/2" in captured.out
    assert "saved artifacts:" in captured.out
    assert "Cross-pool summary" in captured.out
    assert "dai_usdc_001" in captured.out

    expected = {
        "cross_pool_summary.csv",
        "fold_grid_results.csv",
        "fold_summary.csv",
        "full_sample_grid.csv",
        "config.json",
        "report.md",
    }
    assert {path.name for path in output_dir.iterdir()} == expected

    config = json.loads((output_dir / "config.json").read_text())
    assert config["pools"] == ["dai_usdc_001"]
    assert config["quick"] is True

    with (output_dir / "fold_summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert {"pool", "fold", "selected_config", "train_return", "test_return",
            "oos_gap", "oracle_gap", "baseline_gap"}.issubset(rows[0])

    with (output_dir / "cross_pool_summary.csv").open(newline="") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert summary_rows[0]["pool"] == "dai_usdc_001"
    assert "avg_oos_gap" in summary_rows[0]

    with (output_dir / "fold_grid_results.csv").open(newline="") as handle:
        fold_grid_rows = list(csv.DictReader(handle))
    assert len(fold_grid_rows) == len(run_evaluation.build_grid(quick=True)) * 2
    assert {"config", "train_return", "test_return", "train_rank", "test_rank"}.issubset(fold_grid_rows[0])

    with (output_dir / "full_sample_grid.csv").open(newline="") as handle:
        grid_rows = list(csv.DictReader(handle))
    assert len(grid_rows) == len(run_evaluation.build_grid(quick=True))
    assert {"config", "width", "rebalance_threshold", "total_return"}.issubset(grid_rows[0])

    report = (output_dir / "report.md").read_text()
    assert "Cross-pool summary" in report
    assert "oos_gap" in report
