"""Unit tests for the Uniswap v3 math primitives -- the framework's foundation.

Run with ``pytest`` from the repository root after installing the ``dev`` extra.
"""

import math

from clmm_bench import v3_math

TOL = 1e-9


def test_tick_price_roundtrip():
    """price -> tick -> price recovers the original price."""
    for price in (1.0, 100.0, 2000.0, 12345.6):
        assert math.isclose(v3_math.tick_to_price(v3_math.price_to_tick(price)), price, rel_tol=1e-9)


def test_in_range_boundaries():
    """The range includes the lower bound and excludes the upper bound."""
    assert v3_math.in_range(1500, 1500, 2500)
    assert not v3_math.in_range(2500, 1500, 2500)
    assert v3_math.in_range(2000, 1500, 2500)
    assert not v3_math.in_range(1499.99, 1500, 2500)
    assert not v3_math.in_range(2500.01, 1500, 2500)


def test_below_range_is_all_token0():
    """Below the range the position holds only token0."""
    amount0, amount1 = v3_math.position_amounts(1.0, price=1000, lower=1500, upper=2500)
    assert amount0 > 0
    assert amount1 == 0.0


def test_above_range_is_all_token1():
    """Above the range the position holds only token1."""
    amount0, amount1 = v3_math.position_amounts(1.0, price=3000, lower=1500, upper=2500)
    assert amount0 == 0.0
    assert amount1 > 0


def test_in_range_holds_both_tokens():
    """In range the position holds a positive amount of both tokens."""
    amount0, amount1 = v3_math.position_amounts(1.0, price=2000, lower=1500, upper=2500)
    assert amount0 > 0
    assert amount1 > 0


def test_value_matches_amounts():
    """position_value equals amount0 * price + amount1 (the definition)."""
    L, price, lower, upper = 3.0, 2000, 1500, 2500
    amount0, amount1 = v3_math.position_amounts(L, price, lower, upper)
    expected = amount0 * price + amount1
    assert math.isclose(v3_math.position_value(L, price, lower, upper), expected, rel_tol=TOL)


def test_value_linear_in_liquidity():
    """Value scales linearly with liquidity."""
    base = v3_math.position_value(1.0, 2000, 1500, 2500)
    assert math.isclose(v3_math.position_value(10.0, 2000, 1500, 2500), 10 * base, rel_tol=TOL)


def test_liquidity_for_value_roundtrip():
    """liquidity_for_value inverts position_value across all three regimes."""
    for price in (1000, 2000, 3000):  # below, in, above the range
        L = v3_math.liquidity_for_value(10_000, price, 1500, 2500)
        assert math.isclose(v3_math.position_value(L, price, 1500, 2500), 10_000, rel_tol=1e-9)


def test_invalid_range_raises():
    """A non-increasing or non-positive range is rejected."""
    for lower, upper in ((2500, 1500), (0, 1000), (-1, 1)):
        try:
            v3_math.position_amounts(1.0, 2000, lower, upper)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for range (%s, %s)" % (lower, upper))


def test_invalid_price_raises():
    """Non-positive prices are rejected explicitly."""
    for price in (0.0, -1.0):
        try:
            v3_math.price_to_tick(price)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for price %s" % price)


def test_negative_liquidity_raises():
    """Negative liquidity is not a valid position state."""
    try:
        v3_math.position_amounts(-1.0, 2000, 1500, 2500)
    except ValueError:
        return
    raise AssertionError("expected ValueError for negative liquidity")
