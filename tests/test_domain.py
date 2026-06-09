"""Tests for core domain-object validation."""

from clmm_bench import LPPosition, MarketState, Pool


def _assert_value_error(factory) -> None:
    try:
        factory()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_market_state_rejects_invalid_numeric_inputs():
    """Prices must be positive and fee-model inputs cannot be negative."""
    _assert_value_error(lambda: MarketState(timestamp=0.0, price=0.0))
    _assert_value_error(lambda: MarketState(timestamp=0.0, price=1.0, volume=-1.0))
    _assert_value_error(
        lambda: MarketState(timestamp=0.0, price=1.0, active_liquidity=-1.0)
    )


def test_pool_rejects_invalid_fee_tiers():
    """A pool fee must be a fraction in ``[0, 1)``."""
    _assert_value_error(lambda: Pool(fee_tier=-0.001))
    _assert_value_error(lambda: Pool(fee_tier=1.0))


def test_position_rejects_invalid_range_and_liquidity():
    """A position needs an increasing positive range and non-negative liquidity."""
    _assert_value_error(lambda: LPPosition(lower=2.0, upper=1.0, liquidity=1.0))
    _assert_value_error(lambda: LPPosition(lower=1.0, upper=2.0, liquidity=-1.0))
