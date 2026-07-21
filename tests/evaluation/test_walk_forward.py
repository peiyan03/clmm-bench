"""Tests for walk-forward fold construction."""

import pytest

from clmm_bench.analysis.evaluation import make_walk_forward_folds


def test_make_walk_forward_folds_builds_rolling_month_windows():
    folds = make_walk_forward_folds(
        "2026-01-15",
        "2026-12-01",
        train_months=3,
        test_months=2,
        step_months=2,
    )

    # A start that is not month-aligned is snapped down to the first of its month.
    assert folds[0].train_start == "2026-01-01T00:00:00Z"
    assert folds[0].train_end == "2026-04-01T00:00:00Z"
    assert folds[0].test_start == "2026-04-01T00:00:00Z"
    assert folds[0].test_end == "2026-06-01T00:00:00Z"
    assert folds[1].train_start == "2026-03-01T00:00:00Z"


def test_folds_are_contiguous_and_non_overlapping_train_to_test():
    folds = make_walk_forward_folds("2023-07-01", "2026-06-01")

    for fold in folds:
        # Test begins exactly where training ends: no leakage, no gap.
        assert fold.test_start == fold.train_end
        assert fold.train_start < fold.train_end < fold.test_end


def test_walk_forward_validation_errors():
    with pytest.raises(ValueError):
        make_walk_forward_folds("2026-01-01", "2026-02-01", train_months=0)
    with pytest.raises(ValueError):
        make_walk_forward_folds("2026-02-01", "2026-01-01")
    # Window too short for even one train+test pair.
    with pytest.raises(ValueError):
        make_walk_forward_folds("2026-01-01", "2026-02-01", train_months=3)
