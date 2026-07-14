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
