"""Performance metrics computed from the simulation history.

All metrics are pure functions of the :class:`~clmm_bench.engine.StepRecord`
list produced by the engine, so adding a new metric never requires touching the
simulation. Monetary values are in token1 units.
"""

from typing import Sequence

from ..engine import StepRecord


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


def principal_vs_hodl(records: Sequence[StepRecord]) -> float:
    """Final LP principal performance versus holding the initial deposit.

    Excludes fees. For passive positions this is the usual impermanent-loss
    comparison. For active positions it also includes realized divergence loss
    and rebalance costs, so calling it impermanent loss would be misleading.
    """
    if not records:
        return 0.0
    last = records[-1]
    if last.hodl_value == 0:
        return 0.0
    return last.position_value / last.hodl_value - 1.0


def rebalance_costs(records: Sequence[StepRecord]) -> float:
    """Total transaction costs charged by rebalances, in token1 units."""
    return sum(record.rebalance_cost for record in records)


def time_in_range(records: Sequence[StepRecord]) -> float:
    """Fraction of steps the position was in range (earning fees)."""
    if not records:
        return 0.0
    return sum(1 for r in records if r.in_range) / len(records)


def rebalance_count(records: Sequence[StepRecord]) -> int:
    """Total number of rebalances over the run."""
    return sum(1 for r in records if r.rebalanced)
