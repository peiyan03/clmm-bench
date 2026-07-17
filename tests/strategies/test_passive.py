"""Unit tests for PassiveStrategy (strategy logic only, no engine).

PassiveStrategy is the control baseline: it opens one fixed range around the
first price and never rebalances. These tests pin that behaviour directly.
"""

import pytest

from clmm_bench import LPPosition, MarketState, PassiveStrategy


def _state(price: float) -> MarketState:
    return MarketState(timestamp=0.0, price=price)


def test_initial_range_is_symmetric_band_around_first_price():
    strat = PassiveStrategy(width=0.5)
    lower, upper = strat.initial_range(_state(2_000.0))
    assert lower == pytest.approx(2_000.0 / 1.5)  # ratio-symmetric: 2000 / (1 + 0.5)
    assert upper == pytest.approx(2_000.0 * 1.5)  # 2000 * (1 + 0.5)


def test_initial_range_respects_width():
    lower, upper = PassiveStrategy(width=0.1).initial_range(_state(2_000.0))
    assert lower == pytest.approx(2_000.0 / 1.1)  # 2000 / (1 + 0.1)
    assert upper == pytest.approx(2_000.0 * 1.1)  # 2000 * (1 + 0.1)


def test_rebalance_always_holds_even_after_large_move():
    strat = PassiveStrategy(width=0.1)
    position = LPPosition(lower=1_800.0, upper=2_200.0, liquidity=1.0)
    # In range and far out of range both hold: passive never rebalances.
    assert strat.rebalance(_state(2_000.0), position) is None
    assert strat.rebalance(_state(10_000.0), position) is None
    assert strat.rebalance(_state(100.0), position) is None


@pytest.mark.parametrize("bad_width", [-0.1, 0.0, 1.0, 1.5])
def test_constructor_rejects_out_of_range_width(bad_width):
    with pytest.raises(ValueError):
        PassiveStrategy(width=bad_width)


def test_constructor_accepts_interior_width():
    assert PassiveStrategy(width=0.25).width == 0.25
