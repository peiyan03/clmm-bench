"""Focused unit tests for the fee accrual model."""

import pytest

from clmm_bench import LPPosition, MarketState, accrue_fee


def test_accrue_fee_zero_out_of_range():
    position = LPPosition(lower=100.0, upper=110.0, liquidity=10.0)
    state = MarketState(timestamp=0.0, price=120.0, volume=1_000.0, active_liquidity=100.0)

    assert accrue_fee(position, state, fee_tier=0.003) == 0.0


def test_accrue_fee_uses_liquidity_share_when_pool_liquidity_available():
    position = LPPosition(lower=100.0, upper=200.0, liquidity=10.0)
    state = MarketState(timestamp=0.0, price=150.0, volume=1_000.0, active_liquidity=5.0)

    assert accrue_fee(position, state, fee_tier=0.003) == pytest.approx(2.0)


@pytest.mark.parametrize("active_liquidity", [None, 0.0])
def test_accrue_fee_captures_full_fees_when_pool_liquidity_unavailable(active_liquidity):
    position = LPPosition(lower=100.0, upper=200.0, liquidity=10.0)
    state = MarketState(
        timestamp=0.0,
        price=150.0,
        volume=1_000.0,
        active_liquidity=active_liquidity,
    )

    assert accrue_fee(position, state, fee_tier=0.003) == pytest.approx(3.0)


# --- intra-bar eligibility: fee scales by the fraction of the bar in range ------

def test_bar_fully_inside_range_earns_full_fee():
    position = LPPosition(lower=100.0, upper=200.0, liquidity=10.0)
    state = MarketState(timestamp=0.0, price=150.0, volume=1_000.0,
                        active_liquidity=None, high=160.0, low=140.0)
    assert accrue_fee(position, state, fee_tier=0.003) == pytest.approx(3.0)


def test_partial_overlap_earns_pro_rata_fee():
    # Range [100, 110]; bar spans [100, 120] -> half of the span is in range.
    position = LPPosition(lower=100.0, upper=110.0, liquidity=10.0)
    state = MarketState(timestamp=0.0, price=105.0, volume=1_000.0,
                        active_liquidity=None, high=120.0, low=100.0)
    assert accrue_fee(position, state, fee_tier=0.003) == pytest.approx(1.5)  # 0.5 fraction


def test_close_out_of_range_but_bar_touched_still_earns():
    """The core fix: a close-only check would score this zero; the bar was in range."""
    position = LPPosition(lower=100.0, upper=110.0, liquidity=10.0)
    # Close 118 is OUT of [100, 110], but the bar dipped to 108 -> overlap [108, 110].
    state = MarketState(timestamp=0.0, price=118.0, volume=1_000.0,
                        active_liquidity=None, high=120.0, low=108.0)
    # overlap 2 / span 12 = 1/6 -> fee 0.003 * 1000 * 1/6
    assert accrue_fee(position, state, fee_tier=0.003) == pytest.approx(0.5)
    # And the close-only model (no high/low) would indeed score it zero:
    close_only = MarketState(timestamp=0.0, price=118.0, volume=1_000.0, active_liquidity=None)
    assert accrue_fee(position, close_only, fee_tier=0.003) == 0.0


def test_bar_entirely_outside_range_earns_nothing():
    position = LPPosition(lower=100.0, upper=110.0, liquidity=10.0)
    state = MarketState(timestamp=0.0, price=130.0, volume=1_000.0,
                        active_liquidity=None, high=135.0, low=125.0)
    assert accrue_fee(position, state, fee_tier=0.003) == 0.0
