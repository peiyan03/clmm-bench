"""Activity metrics: rebalance counts, rebalance costs, and time in range."""

from typing import Sequence

from ...system.engine import StepRecord
from .settings import HOURLY_PERIODS_PER_YEAR
from .returns import fee_income


def rebalance_costs(records: Sequence[StepRecord]) -> float:
    """Total transaction costs charged by rebalances, in token1 units."""
    return sum(record.rebalance_cost for record in records)


def time_in_range(records: Sequence[StepRecord]) -> float:
    """Fraction of time the position was in range (earning fees).

    Averages each bar's intra-bar in-range fraction, so it is consistent with the
    fee model's eligibility rather than an all-or-nothing check on the close.
    """
    if not records:
        return 0.0
    return sum(r.in_range_fraction for r in records) / len(records)


def out_of_range_time(records: Sequence[StepRecord]) -> float:
    """Fraction of steps the position was out of range (earning no fees).

    The complement of :func:`time_in_range`; the objective's "out-of-range time".
    """
    if not records:
        return 0.0
    return 1.0 - time_in_range(records)


def rebalance_count(records: Sequence[StepRecord]) -> int:
    """Total number of rebalances over the run."""
    return sum(1 for r in records if r.rebalanced)


def rebalance_frequency(
    records: Sequence[StepRecord], periods_per_year: float = HOURLY_PERIODS_PER_YEAR
) -> float:
    """Rebalances per year, annualised from the number of bars (dimensionless)."""
    if not records:
        return 0.0
    return rebalance_count(records) / len(records) * periods_per_year


def capital_efficiency(records: Sequence[StepRecord], initial_capital: float) -> float:
    """Realised fee yield: fees earned per unit of capital deployed.

    - ``fee_income / initial_capital`` (dimensionless; higher is better).
    - Outcome-based, i.e. how much fee income did the capital actually earn over the run?
    """
    if initial_capital <= 0:
        return 0.0
    return fee_income(records) / initial_capital
