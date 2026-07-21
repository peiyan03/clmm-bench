"""Unit tests for ResetStrategy (strategy logic only, no engine).

These cover the strategy's own decision rules -- the ratio-symmetric range band
and the in-range/out-of-range rebalance trigger. The engine-level accounting of a
rebalance (costs, fee timing) is covered separately in tests/engine/test_engine.py.
"""

import pytest

from clmm_bench import LPPosition, MarketState, ResetStrategy


def _state(price: float) -> MarketState:
    return MarketState(timestamp=0.0, price=price)


def _band(price: float, width: float):
    """The ratio-symmetric band the strategy builds at ``price``."""
    return price / (1 + width), price * (1 + width)


def _position(price: float, width: float) -> LPPosition:
    lower, upper = _band(price, width)
    return LPPosition(lower=lower, upper=upper, liquidity=1.0)


def test_initial_range_is_band_around_first_price():
    got = ResetStrategy(width=0.1).initial_range(_state(2_000.0))
    assert got == pytest.approx(_band(2_000.0, 0.1))


def test_rebalance_holds_while_price_in_range():
    strat = ResetStrategy(width=0.1)
    position = _position(2_000.0, 0.1)
    strat.initial_range(_state(2_000.0))
    assert strat.rebalance(_state(2_000.0), position) is None  # in range -> hold


def test_rebalance_recentres_when_price_leaves_range():
    strat = ResetStrategy(width=0.1)
    position = _position(2_000.0, 0.1)
    strat.initial_range(_state(2_000.0))
    new_range = strat.rebalance(_state(2_500.0), position)  # above upper -> reset
    assert new_range == pytest.approx(_band(2_500.0, 0.1))


def test_rebalance_recentres_when_price_falls_below_range():
    strat = ResetStrategy(width=0.1)
    position = _position(2_000.0, 0.1)
    strat.initial_range(_state(2_000.0))
    new_range = strat.rebalance(_state(1_000.0), position)  # below lower -> reset
    assert new_range == pytest.approx(_band(1_000.0, 0.1))


def test_threshold_rebalance_can_trigger_inside_range():
    strat = ResetStrategy(width=0.2, rebalance_threshold=0.05)
    position = _position(1_000.0, 0.2)  # geometric centre = 1000
    strat.initial_range(_state(1_000.0))
    # 1060 is inside the band but 6% off the centre >= 5% threshold -> reset.
    new_range = strat.rebalance(_state(1_060.0), position)
    assert new_range == pytest.approx(_band(1_060.0, 0.2))


def test_threshold_rebalance_holds_below_threshold():
    strat = ResetStrategy(width=0.2, rebalance_threshold=0.05)
    position = _position(1_000.0, 0.2)  # geometric centre = 1000
    strat.initial_range(_state(1_000.0))
    # 1040 is only 4% off the centre (< 5% threshold) and in range -> hold.
    assert strat.rebalance(_state(1_040.0), position) is None


def test_threshold_center_from_position_not_stored_state():
    """The trigger centre comes from the position's range, so it can't desync."""
    strat = ResetStrategy(width=0.2, rebalance_threshold=0.05)
    position = _position(1_000.0, 0.2)
    strat.initial_range(_state(1_000.0))
    new_range = strat.rebalance(_state(1_060.0), position)
    assert new_range is not None
    new_position = LPPosition(lower=new_range[0], upper=new_range[1], liquidity=1.0)
    # New centre is 1060; 1100 is 3.8% off it (< 5%) and in range -> hold.
    assert strat.rebalance(_state(1_100.0), new_position) is None


@pytest.mark.parametrize("bad_width", [-0.1, 0.0, 1.0, 1.5])
def test_constructor_rejects_out_of_range_width(bad_width):
    with pytest.raises(ValueError):
        ResetStrategy(width=bad_width)


@pytest.mark.parametrize("bad_threshold", [-0.1, 0.0])
def test_constructor_rejects_bad_rebalance_threshold(bad_threshold):
    with pytest.raises(ValueError):
        ResetStrategy(width=0.1, rebalance_threshold=bad_threshold)
