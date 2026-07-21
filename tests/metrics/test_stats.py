"""Tests for the shared statistical helpers."""

import pytest

from clmm_bench.analysis.metrics import pearson


def test_pearson_perfect_positive():
    assert pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)


def test_pearson_perfect_negative():
    assert pearson([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]) == pytest.approx(-1.0)


def test_pearson_zero_for_degenerate_input():
    assert pearson([1.0], [1.0]) == 0.0            # < 2 points
    assert pearson([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0  # zero-variance x
