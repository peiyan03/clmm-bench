"""Walk-forward in-sample selection and out-of-sample evaluation."""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Sequence

from ...core.pool import Pool
from ...data.base import DataSource
from ..metrics import HOURLY_PERIODS_PER_YEAR
from .grid import StrategyConfig
from .selection import ScoredConfigResult, evaluate_configs, select_best


@dataclass(frozen=True)
class WalkForwardFold:
    """One train/test calendar window."""

    train_start: str
    train_end: str
    test_start: str
    test_end: str


@dataclass(frozen=True)
class WalkForwardResult:
    """Selected in-sample config and its out-of-sample result for one fold."""

    fold: WalkForwardFold
    train_results: tuple[ScoredConfigResult, ...]
    selected_train: ScoredConfigResult
    selected_test: ScoredConfigResult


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


def walk_forward_select(
    source_factory: Callable[[str, str], DataSource],
    configs: Sequence[StrategyConfig],
    pool: Pool,
    folds: Sequence[WalkForwardFold],
    objective: str = "total_return",
    higher_is_better: bool = True,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    periods_per_year: float = HOURLY_PERIODS_PER_YEAR,
) -> tuple[WalkForwardResult, ...]:
    """Select the best config in-sample and evaluate it out-of-sample."""
    if not folds:
        raise ValueError("folds must not be empty")
    results = []
    for fold in folds:
        train_results = evaluate_configs(
            lambda fold=fold: source_factory(fold.train_start, fold.train_end),
            configs,
            pool,
            initial_capital=initial_capital,
            rebalance_cost_pct=rebalance_cost_pct,
            periods_per_year=periods_per_year,
        )
        selected_train = select_best(train_results, objective, higher_is_better)
        selected_test = evaluate_configs(
            lambda fold=fold: source_factory(fold.test_start, fold.test_end),
            (selected_train.config,),
            pool,
            initial_capital=initial_capital,
            rebalance_cost_pct=rebalance_cost_pct,
            periods_per_year=periods_per_year,
        )[0]
        results.append(
            WalkForwardResult(
                fold=fold,
                train_results=train_results,
                selected_train=selected_train,
                selected_test=selected_test,
            )
        )
    return tuple(results)


def snap_to_month_start(value: str) -> str:
    """Return ``value`` snapped to the first of its UTC month.

    Fold boundaries live on the month grid (see :func:`_parse_utc`), so a
    ``start``/``end`` that is not month-aligned is silently rounded down when
    folds are built. Callers use this to record the window that *actually* ran
    rather than the raw argument, and to warn when the two differ.
    """
    return _iso(_parse_utc(value))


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
