"""Walk-forward fold construction: the rolling train/test calendar schedule.

The folds are consumed by :func:`clmm_bench.analysis.evaluation.pool_evaluation.
run_pool_evaluation`, which runs the whole grid on each fold so it can report
oracle and fixed-reference gaps alongside the selected config.
"""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class WalkForwardFold:
    """One train/test calendar window."""

    train_start: str
    train_end: str
    test_start: str
    test_end: str


def make_walk_forward_folds(
    start: str,
    end: str,
    train_months: int = 6,
    test_months: int = 3,
    step_months: int = 1,
) -> tuple[WalkForwardFold, ...]:
    """Build rolling calendar-month train/test folds."""
    if train_months <= 0 or test_months <= 0 or step_months <= 0:
        raise ValueError("train_months, test_months, and step_months must be positive")
    start_dt = _parse_utc(start)
    end_dt = _parse_utc(end)
    if start_dt >= end_dt:
        raise ValueError("start must be before end")

    folds = []
    train_start = start_dt
    while True:
        train_end = _add_months(train_start, train_months)
        test_end = _add_months(train_end, test_months)
        if test_end > end_dt:
            break
        folds.append(
            WalkForwardFold(
                train_start=_iso(train_start),
                train_end=_iso(train_end),
                test_start=_iso(train_end),
                test_end=_iso(test_end),
            )
        )
        train_start = _add_months(train_start, step_months)
    if not folds:
        raise ValueError("window is too short for the requested walk-forward schedule")
    return tuple(folds)


def _parse_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _add_months(dt: datetime, months: int) -> datetime:
    month0 = dt.month - 1 + months
    year = dt.year + month0 // 12
    month = month0 % 12 + 1
    return dt.replace(year=year, month=month)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
