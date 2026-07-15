"""Tests for the historical baseline experiment runner."""

import importlib.util
from pathlib import Path


RUNNER_PATH = Path(__file__).parents[2] / "experiments" / "run_historical.py"
SPEC = importlib.util.spec_from_file_location("run_historical", RUNNER_PATH)
run_historical = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_historical)


def _write_fixture(path: Path) -> None:
    import pandas as pd

    pd.DataFrame(
        {
            "ts": [
                "2026-01-01T00:00:00Z",
                "2026-01-01T01:00:00Z",
                "2026-01-01T02:00:00Z",
            ],
            "price_close": [2_000.0, 2_050.0, 2_100.0],
            "volume_usdc": [0.0, 1_000_000.0, 1_000_000.0],
            "liquidity_close": [5e15, 5e15, 5e15],
        }
    ).to_parquet(path)


def test_benchmark_runs_all_strategies_on_same_window(tmp_path):
    path = tmp_path / "bars.parquet"
    _write_fixture(path)

    results = run_historical.run_benchmark(path, start="2026-01-01", end="2026-01-02")

    assert [result.name for result in results] == [
        "Passive wide (width=0.5)",
        "Passive narrow (width=0.1)",
        "Reset narrow (width=0.1)",
    ]
    assert [result.bars for result in results] == [3, 3, 3]


def test_benchmark_rejects_empty_window(tmp_path):
    path = tmp_path / "bars.parquet"
    _write_fixture(path)

    try:
        run_historical.run_benchmark(path, start="2027-01-01")
    except ValueError as exc:
        assert "no market bars" in str(exc)
        return

    raise AssertionError("expected ValueError for an empty historical window")


def test_data_path_for_pool_uses_requested_directory(tmp_path):
    path = run_historical.data_path_for_pool(
        "dai_usdc_001",
        data_dir=tmp_path,
    )

    assert path == tmp_path / "dai_usdc_001_hour.parquet"


def test_cli_runs_with_explicit_data_path(tmp_path, capsys):
    path = tmp_path / "bars.parquet"
    _write_fixture(path)

    status = run_historical.main([
        "--data",
        str(path),
        "--start",
        "2026-01-01",
        "--end",
        "2026-01-02",
    ])

    captured = capsys.readouterr()
    assert status == 0
    assert "CLMM-Bench historical baseline | USDC/WETH 0.05%" in captured.out
    assert "Passive wide (width=0.5)" in captured.out
