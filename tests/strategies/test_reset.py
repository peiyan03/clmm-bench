"""Unit tests for ResetStrategy (strategy logic only, no engine).

These cover the strategy's own decision rules -- the range band and the
in-range/out-of-range rebalance trigger. The engine-level accounting of a
rebalance (costs, fee timing) is covered separately in tests/engine/test_engine.py.
"""

import pytest

from clmm_bench import LPPosition, MarketState, ResetStrategy


def _state(price: float) -> MarketState:
    return MarketState(timestamp=0.0, price=price)


def test_initial_range_is_band_around_first_price():
    lower, upper = ResetStrategy(width=0.1).initial_range(_state(2_000.0))
    assert lower == pytest.approx(1_800.0)  # 2000 * (1 - 0.1)
    assert upper == pytest.approx(2_200.0)  # 2000 * (1 + 0.1)


def test_rebalance_holds_while_price_in_range():
    strat = ResetStrategy(width=0.1)
    position = LPPosition(lower=1_800.0, upper=2_200.0, liquidity=1.0)
    assert strat.rebalance(_state(2_000.0), position) is None  # in range -> hold


def test_rebalance_recentres_when_price_leaves_range():
    strat = ResetStrategy(width=0.1)
    position = LPPosition(lower=1_800.0, upper=2_200.0, liquidity=1.0)
    new_range = strat.rebalance(_state(2_500.0), position)  # above upper -> reset
    assert new_range is not None
    lower, upper = new_range
    assert lower == pytest.approx(2_250.0)  # 2500 * (1 - 0.1)
    assert upper == pytest.approx(2_750.0)  # 2500 * (1 + 0.1)


def test_rebalance_recentres_when_price_falls_below_range():
    strat = ResetStrategy(width=0.1)
    position = LPPosition(lower=1_800.0, upper=2_200.0, liquidity=1.0)
    new_range = strat.rebalance(_state(1_000.0), position)  # below lower -> reset
    assert new_range == pytest.approx((900.0, 1_100.0))


@pytest.mark.parametrize("bad_width", [-0.1, 0.0, 1.0, 1.5])
def test_constructor_rejects_out_of_range_width(bad_width):
    with pytest.raises(ValueError):
        ResetStrategy(width=bad_width)
