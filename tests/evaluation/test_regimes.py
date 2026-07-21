"""Tests for robust market-regime classification."""

from datetime import datetime, timedelta, timezone
import math

import pytest

from clmm_bench import MarketState
from clmm_bench.analysis.evaluation import classify_regimes, theil_sen_slope_ci


def _ts(year, month, day, hour=0):
    return datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp()


def _monthly_states(year, month, prices):
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    return [
        MarketState(timestamp=(start + timedelta(days=i)).timestamp(), price=price)
        for i, price in enumerate(prices)
    ]


def test_theil_sen_slope_uses_median_pairwise_slope():
    x = [float(i) for i in range(10)]
    y = [float(i) for i in range(10)]
    y[-1] = 100.0

    slope, low, high = theil_sen_slope_ci(x, y)

    assert slope == pytest.approx(1.0)
    assert low <= slope <= high


def test_classify_regimes_labels_bull_bear_and_chop_months():
    states = []
    states += _monthly_states(2026, 1, [100.0 + i for i in range(20)])
    states += _monthly_states(2026, 2, [120.0 - i for i in range(20)])
    states += _monthly_states(2026, 3, [100.0, 101.0] * 10)

    windows = classify_regimes(states, frequency="month", min_observations=10)

    assert [window.label for window in windows] == ["bull", "bear", "chop"]
    assert [window.observations for window in windows] == [20, 20, 20]


def test_classify_regimes_uses_utc_daily_close_before_grouping():
    states = [
        MarketState(timestamp=_ts(2026, 1, 1, 1), price=100.0),
        MarketState(timestamp=_ts(2026, 1, 1, 23), price=110.0),
        MarketState(timestamp=_ts(2026, 1, 2, 1), price=111.0),
        MarketState(timestamp=_ts(2026, 1, 2, 23), price=121.0),
    ]

    windows = classify_regimes(states, frequency="month", min_observations=2)

    assert len(windows) == 1
    assert windows[0].label == "bull"
    assert windows[0].slope == pytest.approx(math.log(121.0) - math.log(110.0))


def test_quarterly_grouping_combines_three_calendar_months():
    states = []
    states += _monthly_states(2026, 1, [100.0 + i for i in range(10)])
    states += _monthly_states(2026, 2, [110.0 + i for i in range(10)])
    states += _monthly_states(2026, 3, [120.0 + i for i in range(10)])
    states += _monthly_states(2026, 4, [90.0 + i for i in range(10)])

    windows = classify_regimes(states, frequency="quarter", min_observations=10)

    assert len(windows) == 2
    assert windows[0].observations == 30
    assert windows[1].observations == 10


def test_classify_regimes_skips_windows_with_too_few_observations():
    states = _monthly_states(2026, 1, [100.0 + i for i in range(5)])

    assert classify_regimes(states, frequency="month", min_observations=10) == []


def test_regime_validation_errors():
    states = _monthly_states(2026, 1, [100.0, 101.0])

    with pytest.raises(ValueError):
        classify_regimes(states, frequency="week")
    with pytest.raises(ValueError):
        classify_regimes(states, min_observations=1)
    with pytest.raises(ValueError):
        theil_sen_slope_ci([0.0], [1.0])
