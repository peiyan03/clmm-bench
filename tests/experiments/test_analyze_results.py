"""Tests for saved-result diagnostics."""

import csv
import importlib.util
from pathlib import Path


RUNNER_PATH = Path(__file__).parents[2] / "experiments" / "dump" / "analyze_results.py"
SPEC = importlib.util.spec_from_file_location("analyze_results", RUNNER_PATH)
analyze_results = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyze_results)


def _write_fold_grid(path: Path) -> None:
    rows = [
        ("pool_a", 1, "a", 3.0, 1.0),
        ("pool_a", 1, "b", 2.0, 2.0),
        ("pool_a", 1, "c", 1.0, 3.0),
        ("pool_a", 2, "a", 1.0, 1.0),
        ("pool_a", 2, "b", 2.0, 2.0),
        ("pool_a", 2, "c", 3.0, 3.0),
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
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
            ],
        )
        writer.writeheader()
        for pool, fold, config, train_return, test_return in rows:
            writer.writerow({
                "pool": pool,
                "fold": fold,
                "train_start": "2026-01-01T00:00:00Z",
                "train_end": "2026-02-01T00:00:00Z",
                "test_start": "2026-02-01T00:00:00Z",
                "test_end": "2026-03-01T00:00:00Z",
                "config": config,
                "width": 0.1,
                "rebalance_threshold": "",
                "train_return": train_return,
                "test_return": test_return,
                "train_rank": "",
                "test_rank": "",
            })


def test_average_ranks_handles_ties():
    ranks = analyze_results.average_ranks([3.0, 2.0, 2.0, 1.0])

    assert ranks == [1.0, 2.5, 2.5, 4.0]


def test_spearman_known_cases():
    assert analyze_results.spearman([3.0, 2.0, 1.0], [3.0, 2.0, 1.0]) == 1.0
    assert analyze_results.spearman([3.0, 2.0, 1.0], [1.0, 2.0, 3.0]) == -1.0
    assert analyze_results.spearman([1.0, 1.0, 1.0], [3.0, 2.0, 1.0]) == 0.0


def test_analyze_results_writes_ranking_outputs(tmp_path):
    _write_fold_grid(tmp_path / "fold_grid_results.csv")

    rows = analyze_results.analyze_results(tmp_path)

    assert len(rows) == 2
    assert rows[0].spearman == -1.0
    assert rows[1].spearman == 1.0
    assert (tmp_path / "ranking_stability.csv").exists()
    assert (tmp_path / "diagnostics.md").exists()

    with (tmp_path / "ranking_stability.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert {"pool", "fold", "spearman", "selected_config", "oracle_config"}.issubset(csv_rows[0])

    report = (tmp_path / "diagnostics.md").read_text(encoding="utf-8")
    assert "Ranking stability diagnostics" in report
    assert "pool_a" in report
