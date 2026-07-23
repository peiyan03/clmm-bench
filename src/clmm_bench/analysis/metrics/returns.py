"""Return metrics: total return and cumulative fee income."""

from typing import Sequence

from ...system.engine import StepRecord


def total_return(records: Sequence[StepRecord], initial_capital: float) -> float:
    """Total return: final total value (incl. fees) versus initial capital."""
    if not records:
        return 0.0
    return records[-1].total_value / initial_capital - 1.0


def fee_income(records: Sequence[StepRecord]) -> float:
    """Cumulative fee income earned over the run (token1 units)."""
    if not records:
        return 0.0
    return records[-1].accrued_fees
