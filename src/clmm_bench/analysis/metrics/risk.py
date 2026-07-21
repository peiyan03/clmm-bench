"""Risk-adjusted metrics: volatility, Sharpe, Sortino, and maximum drawdown.

All are derived from the per-step total-wealth returns. Annualised measures take
an explicit ``periods_per_year`` because the bar frequency is not encoded in the
data (synthetic timestamps are step indices); the hourly dataset uses
:data:`~clmm_bench.analysis.metrics.HOURLY_PERIODS_PER_YEAR`.
"""

import math
from typing import List, Sequence

from ...system.engine import StepRecord
from .settings import HOURLY_PERIODS_PER_YEAR


def _step_returns(records: Sequence[StepRecord]) -> List[float]:
    """Per-step simple returns of total wealth (``total_value[t]/total_value[t-1] - 1``).

    Private helper shared by the risk metrics. Returns an empty list for fewer
    than two records; a zero prior value contributes a 0.0 return rather than
    dividing by zero.
    """
    values = [r.total_value for r in records]
    returns: List[float] = []
    for prev, cur in zip(values, values[1:]):
        returns.append(cur / prev - 1.0 if prev != 0 else 0.0)
    return returns


def volatility(
    records: Sequence[StepRecord], periods_per_year: float = HOURLY_PERIODS_PER_YEAR
) -> float:
    """Annualised volatility (standard deviation) of per-step total-wealth returns."""
    returns = _step_returns(records)
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    return math.sqrt(variance) * math.sqrt(periods_per_year)


def sharpe_ratio(
    records: Sequence[StepRecord],
    periods_per_year: float = HOURLY_PERIODS_PER_YEAR,
    risk_free: float = 0.0,
) -> float:
    """Annualised Sharpe ratio of total-wealth returns.

    ``risk_free`` is an annual rate, converted to a per-period rate before
    computing excess returns. Returns 0.0 when volatility is zero or there are
    too few observations.
    """
    returns = _step_returns(records)
    if len(returns) < 2:
        return 0.0
    rf_per_period = risk_free / periods_per_year
    excess = [r - rf_per_period for r in returns]
    mean = sum(excess) / len(excess)
    variance = sum((r - mean) ** 2 for r in excess) / (len(excess) - 1)
    std = math.sqrt(variance)
    if std == 0:
        return 0.0
    return mean / std * math.sqrt(periods_per_year)


def sortino_ratio(
    records: Sequence[StepRecord],
    periods_per_year: float = HOURLY_PERIODS_PER_YEAR,
    risk_free: float = 0.0,
) -> float:
    """Annualised Sortino ratio: excess return over *downside* deviation only.

    Downside deviation is the root-mean-square of the negative excess returns
    (averaged over all periods, the standard MAR=risk_free convention -- note this
    divides by N, whereas :func:`volatility` / :func:`sharpe_ratio` use the sample
    variance with n-1; each follows its own standard convention). Returns 0.0 when
    there is no downside or too few observations.
    """
    returns = _step_returns(records)
    if len(returns) < 2:
        return 0.0
    rf_per_period = risk_free / periods_per_year
    excess = [r - rf_per_period for r in returns]
    mean = sum(excess) / len(excess)
    downside = sum(min(0.0, r) ** 2 for r in excess) / len(excess)
    downside_dev = math.sqrt(downside)
    if downside_dev == 0:
        return 0.0
    return mean / downside_dev * math.sqrt(periods_per_year)


def max_drawdown(records: Sequence[StepRecord]) -> float:
    """Maximum drawdown of the total-wealth path (worst peak-to-trough fraction).

    Returned as a non-positive fraction, e.g. ``-0.30`` for a 30% drawdown; 0.0
    when wealth never falls below a running peak.
    """
    if not records:
        return 0.0
    peak = float("-inf")
    worst = 0.0
    for record in records:
        value = record.total_value
        if value > peak:
            peak = value
        if peak > 0:
            drawdown = value / peak - 1.0
            if drawdown < worst:
                worst = drawdown
    return worst
