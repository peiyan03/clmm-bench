"""Tests for the Predictable Loss metric."""

import math
from types import SimpleNamespace

import pytest

from clmm_bench.analysis.metrics import predictable_loss, realized_variance


def _rec(price, in_range=True, position_value=10_000.0):
    return SimpleNamespace(
        price=price,
        in_range=in_range,
        in_range_fraction=1.0 if in_range else 0.0,
        position_value=position_value,
    )


def test_realized_variance_zero_for_flat_price():
    records = [_rec(100.0) for _ in range(5)]
    assert realized_variance(records) == 0.0


def test_realized_variance_sums_squared_log_returns():
    records = [_rec(100.0), _rec(110.0), _rec(100.0)]
    expected = math.log(1.1) ** 2 + math.log(100.0 / 110.0) ** 2
    assert realized_variance(records) == pytest.approx(expected)


def test_realized_variance_respects_in_range_flag():
    records = [_rec(100.0), _rec(110.0, in_range=False), _rec(121.0)]
    # Step 2 (100->110) is out of range and excluded; step 3 (110->121) counts.
    assert realized_variance(records, in_range_only=True) == pytest.approx(math.log(1.1) ** 2)
    assert realized_variance(records, in_range_only=False) == pytest.approx(2 * math.log(1.1) ** 2)


def test_predictable_loss_is_non_positive_and_scales():
    records = [_rec(100.0), _rec(110.0), _rec(105.0), _rec(115.0)]
    base = predictable_loss(records, width=0.10, capital=10_000.0)
    assert base <= 0.0

    # Halving the width doubles the loss magnitude (concentration ~ 1/width).
    narrower = predictable_loss(records, width=0.05, capital=10_000.0)
    assert narrower == pytest.approx(2.0 * base)

    # Doubling capital doubles the loss magnitude.
    bigger = predictable_loss(records, width=0.10, capital=20_000.0)
    assert bigger == pytest.approx(2.0 * base)


def test_predictable_loss_scales_with_variance():
    calm = [_rec(100.0), _rec(101.0), _rec(100.0)]
    wild = [_rec(100.0), _rec(120.0), _rec(100.0)]
    pl_calm = predictable_loss(calm, width=0.10, capital=10_000.0)
    pl_wild = predictable_loss(wild, width=0.10, capital=10_000.0)
    assert abs(pl_wild) > abs(pl_calm)


def test_predictable_loss_validates_width_and_handles_empty():
    with pytest.raises(ValueError):
        predictable_loss([_rec(100.0)], width=0.0)
    assert predictable_loss([], width=0.1) == 0.0


def test_predictable_loss_defaults_capital_to_opening_position():
    records = [_rec(100.0, position_value=5_000.0), _rec(110.0)]
    default = predictable_loss(records, width=0.10)
    explicit = predictable_loss(records, width=0.10, capital=5_000.0)
    assert default == pytest.approx(explicit)
