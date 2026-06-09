"""Uniswap v3 concentrated-liquidity math primitives.

This module is the numerical foundation of CLMM-Bench. Everything downstream
(position valuation, fee accrual, metrics) depends on these formulas being
correct, so they are kept here in isolation and covered by unit tests
(``tests/test_v3_math.py``).

Price convention
----------------
Throughout the framework, ``price`` (p) is the price of *token0 denominated in
token1* -- i.e. how many units of token1 one unit of token0 is worth. For an
ETH-USDC pool with token0 = ETH and token1 = USDC, ``price`` is therefore the
USDC price of one ETH. Values returned by :func:`position_value` are in token1
units (the numeraire).

A position is defined by a liquidity amount ``L`` and a price range
``[lower, upper)`` with ``lower < upper``. The position is *in range* (earning
fees) only while ``lower <= price < upper``.

References
----------
Adams et al. (2021), Uniswap v3 Core; Elsts (2021), Liquidity Math in Uniswap v3.
"""

import math

# Uniswap v3 discretises prices onto "ticks", where each tick is a 0.01%
# (one basis point) step: price(tick) = TICK_BASE ** tick.
TICK_BASE = 1.0001


def price_to_tick(price: float) -> float:
    """Return the (real-valued) tick index corresponding to ``price``.

    Inverse of :func:`tick_to_price`. The result is *not* rounded to a pool's
    tick spacing; callers needing a valid initialised tick should round it.
    """
    if price <= 0:
        raise ValueError("price must be positive")
    return math.log(price) / math.log(TICK_BASE)


def tick_to_price(tick: float) -> float:
    """Return the price at tick index ``tick`` (inverse of :func:`price_to_tick`)."""
    return TICK_BASE ** tick


def in_range(price: float, lower: float, upper: float) -> bool:
    """Return whether ``price`` lies in the half-open active range."""
    return lower <= price < upper


def position_amounts(
    liquidity: float, price: float, lower: float, upper: float
) -> tuple[float, float]:
    """Return the ``(amount0, amount1)`` token reserves held by a position.

    For a position of ``liquidity`` over ``[lower, upper]`` at the current
    ``price``, returns the amount of token0 and token1 it is composed of. There
    are three regimes:

    * ``price <= lower`` -- below the range: entirely token0.
    * ``lower < price < upper`` -- in range: a mix of both tokens.
    * ``price >= upper`` -- above the range: entirely token1.

    Uses the standard closed-form Uniswap v3 reserve formulas (Elsts, 2021),
    expressed in terms of square-root prices.
    """
    if liquidity < 0:
        raise ValueError("liquidity must be non-negative")
    if price <= 0:
        raise ValueError("price must be positive")
    if lower <= 0 or upper <= 0 or lower >= upper:
        raise ValueError("require 0 < lower < upper")

    sqrt_lower = math.sqrt(lower)
    sqrt_upper = math.sqrt(upper)

    if price <= lower:
        # Price below range: all liquidity sits in token0.
        amount0 = liquidity * (1.0 / sqrt_lower - 1.0 / sqrt_upper)
        amount1 = 0.0
    elif price >= upper:
        # Price above range: all liquidity sits in token1.
        amount0 = 0.0
        amount1 = liquidity * (sqrt_upper - sqrt_lower)
    else:
        # In range: split between the two tokens.
        sqrt_price = math.sqrt(price)
        amount0 = liquidity * (1.0 / sqrt_price - 1.0 / sqrt_upper)
        amount1 = liquidity * (sqrt_price - sqrt_lower)

    return amount0, amount1


def position_value(liquidity: float, price: float, lower: float, upper: float) -> float:
    """Return the value of a position in token1 units (the numeraire).

    ``value = amount0 * price + amount1``: token0 holdings are converted to
    token1 at the current ``price`` and added to the token1 holdings. Excludes
    any accrued fees.
    """
    amount0, amount1 = position_amounts(liquidity, price, lower, upper)
    return amount0 * price + amount1


def liquidity_for_value(value: float, price: float, lower: float, upper: float) -> float:
    """Return the liquidity ``L`` whose position is worth ``value`` (token1).

    Inverse of :func:`position_value`: given a capital budget in token1 and the
    range to deploy into, solve for the liquidity that exactly consumes that
    budget at the current ``price``. Because :func:`position_value` is linear in
    ``L``, this is a single division by the value of one unit of liquidity.
    """
    if value <= 0:
        raise ValueError("value must be positive")
    unit_value = position_value(1.0, price, lower, upper)
    if unit_value <= 0:
        raise ValueError("range produces non-positive unit value at this price")
    return value / unit_value
