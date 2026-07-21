"""Market-regime classification from historical prices.

Regimes are labelled on fixed calendar windows using a robust Theil-Sen trend
estimate on daily log closes. The labels are descriptive, not predictive:
``bull`` means a clearly positive trend, ``bear`` a clearly negative trend, and
``chop`` no statistically clear direction over that window.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from statistics import NormalDist, median
from typing import Iterable, List, Literal, Sequence, Tuple

from ...core.market import MarketState

RegimeLabel = Literal["bull", "bear", "chop"]
WindowFrequency = Literal["month", "quarter"]


@dataclass(frozen=True)
class RegimeWindow:
    """One classified calendar window."""

    label: RegimeLabel
    start: float
    end: float
    observations: int
    slope: float
    low_slope: float
    high_slope: float


def classify_regimes(
    states: Iterable[MarketState],
    frequency: WindowFrequency = "month",
    min_observations: int = 10,
    confidence: float = 0.95,
) -> List[RegimeWindow]:
    """Classify fixed windows as bull, bear, or chop.

    The input may be hourly or finer. Prices are first reduced to one UTC daily
    close per day, then grouped into non-overlapping calendar months or quarters.
    Windows with too few observations are skipped.
    """
    if min_observations < 2:
        raise ValueError("min_observations must be at least 2")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if frequency not in ("month", "quarter"):
        raise ValueError("frequency must be 'month' or 'quarter'")

    daily_closes = _daily_closes(states)
    windows = _group_by_calendar_window(daily_closes, frequency)
    results: List[RegimeWindow] = []
    for window in windows:
        if len(window) < min_observations:
            continue
        x = [float(i) for i in range(len(window))]
        y = [math.log(price) for _, price in window]
        slope, low_slope, high_slope = theil_sen_slope_ci(x, y, confidence)
        label = _label_from_ci(low_slope, high_slope)
        start = window[0][0]
        end = _next_window_start(window[-1][0], frequency)
        results.append(
            RegimeWindow(
                label=label,
                start=start,
                end=end,
                observations=len(window),
                slope=slope,
                low_slope=low_slope,
                high_slope=high_slope,
            )
        )
    return results


def theil_sen_slope_ci(
    x: Sequence[float],
    y: Sequence[float],
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """Return Theil-Sen slope and an approximate slope confidence interval."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    if len(x) < 2:
        raise ValueError("at least two observations are required")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    slopes = []
    for i in range(len(x) - 1):
        for j in range(i + 1, len(x)):
            dx = x[j] - x[i]
            if dx == 0:
                continue
            slopes.append((y[j] - y[i]) / dx)
    if not slopes:
        raise ValueError("at least two distinct x values are required")

    slopes.sort()
    slope = float(median(slopes))
    low, high = _sen_slope_interval(slopes, len(x), confidence)
    return slope, low, high


def _label_from_ci(low_slope: float, high_slope: float) -> RegimeLabel:
    if low_slope > 0:
        return "bull"
    if high_slope < 0:
        return "bear"
    return "chop"


def _daily_closes(states: Iterable[MarketState]) -> List[Tuple[float, float]]:
    closes = {}
    for state in states:
        day = _utc_datetime(state.timestamp).date()
        closes[day] = state
    return [
        (_timestamp(datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)), state.price)
        for day, state in sorted(closes.items())
    ]


def _group_by_calendar_window(
    observations: Sequence[Tuple[float, float]],
    frequency: WindowFrequency,
) -> List[List[Tuple[float, float]]]:
    grouped = {}
    order = []
    for timestamp, price in observations:
        dt = _utc_datetime(timestamp)
        key = (dt.year, dt.month if frequency == "month" else 3 * ((dt.month - 1) // 3) + 1)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append((timestamp, price))
    return [grouped[key] for key in order]


def _sen_slope_interval(
    sorted_slopes: Sequence[float],
    n_observations: int,
    confidence: float,
) -> Tuple[float, float]:
    n_slopes = len(sorted_slopes)
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    var_s = n_observations * (n_observations - 1) * (2 * n_observations + 5) / 18.0
    c_alpha = z * math.sqrt(var_s)
    lower_rank = max(0, int(math.floor((n_slopes - c_alpha) / 2.0)))
    upper_rank = min(n_slopes - 1, int(math.ceil((n_slopes + c_alpha) / 2.0)))
    return float(sorted_slopes[lower_rank]), float(sorted_slopes[upper_rank])


def _next_window_start(timestamp: float, frequency: WindowFrequency) -> float:
    dt = _utc_datetime(timestamp)
    if frequency == "month":
        year = dt.year + (1 if dt.month == 12 else 0)
        month = 1 if dt.month == 12 else dt.month + 1
    else:
        month = 3 * ((dt.month - 1) // 3) + 4
        year = dt.year + (1 if month > 12 else 0)
        month = month - 12 if month > 12 else month
    return _timestamp(datetime(year, month, 1, tzinfo=timezone.utc))


def _utc_datetime(timestamp: float) -> datetime:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc)


def _timestamp(dt: datetime) -> float:
    return dt.timestamp()
