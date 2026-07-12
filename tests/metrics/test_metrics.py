"""Tests for performance-metric definitions."""

import math

from clmm_bench import StepRecord, metrics


def _record(position_value: float, hodl_value: float, rebalance_cost: float = 0.0) -> StepRecord:
    return StepRecord(
        timestamp=0.0,
        price=100.0,
        in_range=True,
        position_value=position_value,
        accrued_fees=0.0,
        total_value=position_value,
        hodl_value=hodl_value,
        rebalanced=rebalance_cost > 0,
        rebalance_cost=rebalance_cost,
    )


def test_principal_vs_hodl_uses_principal_only():
    """The metric should compare LP principal with the HODL baseline."""
    assert math.isclose(metrics.principal_vs_hodl([_record(90.0, 100.0)]), -0.1)


def test_rebalance_costs_sum_history():
    """Explicit transaction costs should be additive across records."""
    assert metrics.rebalance_costs([_record(100.0, 100.0, 1.0), _record(99.0, 100.0, 2.0)]) == 3.0
