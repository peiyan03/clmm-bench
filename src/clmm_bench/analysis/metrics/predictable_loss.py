"""Predictable Loss (Cartea, Drissi & Monga 2024), computed pool-natively.

Cartea et al. decompose an LP's wealth into fees plus a *predictable loss* (PL):
the deterministic drag a concentrated liquidity position suffers from its negative
convexity (gamma) as the price diffuses. It is the AMM analogue of an option's
theta -- the position is short gamma, so realised variance is mechanically costly.
Crucially PL is computable from the pool's *own* price path; no centralised-exchange
reference feed is required.

The instantaneous predictable loss of a short-gamma position is
``(1/2)|V''(S)| S^2 sigma^2 dt``. For a Uniswap v3 position of value ``C``
concentrated in a symmetric relative half-width ``w`` around the price, the value
curvature scales with the concentration ``1/w``, giving the leading-order form

    PL  =  -(C / (2 w)) * sum_{t in range} r_t^2 ,   r_t = ln(S_t / S_{t-1}),

i.e. PL is proportional to realised variance and inversely proportional to range
width -- narrower ranges and more volatile pools lose more. This is the mechanism
behind the overfitting finding: the in-sample-optimal width is optimal only for the
in-sample volatility, so when volatility shifts the optimum moves and the ranking
breaks. PL accrues only while the position is *in range* (out of range the position
is single-sided and no longer short gamma).

We report PL up to this leading ``sigma^2 / w`` scaling (token1 units, <= 0). The
exact multiplicative constant depends on the v3 tick geometry; calibrating it
against the position's realised divergence (``pnl_decomposition.divergence_loss``)
is the validation step, not a free parameter of the mechanism.
"""

import math
from typing import Optional, Sequence

from ...system.engine import StepRecord


def realized_variance(records: Sequence[StepRecord], in_range_only: bool = True) -> float:
    """Sum of squared log price returns over the run.

    With ``in_range_only`` (default) each bar's squared return is weighted by the
    fraction of the bar the position spent in range, matching where predictable
    loss actually accrues (and staying consistent with intra-bar fee eligibility).
    """
    total = 0.0
    previous: Optional[float] = None
    for record in records:
        price = record.price
        if previous is not None and previous > 0.0 and price > 0.0:
            weight = record.in_range_fraction if in_range_only else 1.0
            log_return = math.log(price / previous)
            total += weight * log_return * log_return
        previous = price
    return total


def predictable_loss(
    records: Sequence[StepRecord],
    width: float,
    capital: Optional[float] = None,
) -> float:
    """Leading-order Predictable Loss (<= 0) for a run of half-width ``width``.

    ``capital`` defaults to the opening position value. The result is in token1
    units and scales as ``-capital * realised_variance / (2 * width)``.
    """
    if width <= 0.0:
        raise ValueError("width must be positive")
    if not records:
        return 0.0
    principal = capital if capital is not None else records[0].position_value
    variance = realized_variance(records, in_range_only=True)
    return -(principal / (2.0 * width)) * variance
