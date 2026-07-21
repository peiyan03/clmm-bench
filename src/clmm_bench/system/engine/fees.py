"""Fee accrual model for the simulation engine.

Fees are attributed with a simple linear *liquidity-share* model::

    fee_step = fee_tier * volume * (L / (active_liquidity + L)) * in_range_fraction

``active_liquidity`` is the existing pool liquidity before adding the simulated
position. If it is unavailable, the position is assumed to capture the full
``fee_tier * volume`` while in range.

``in_range_fraction`` is the share of the bar the price spent inside the
position's range. When the bar's ``high``/``low`` are available it is the overlap
of ``[low, high]`` with ``[lower, upper]`` divided by the bar's span ``high-low``
(a uniform-distribution approximation, since the intra-bar path is unknown).
When they are not, it collapses to an all-or-nothing check on the close price --
the original close-only behaviour, and what synthetic data and quiet (zero-volume)
reindexed hours use.

This intentionally simple assumption is isolated here so it can be refined -- and
sensitivity-tested against bar granularity -- without touching the engine loop.
"""

from ...core.market import MarketState
from ...core.position import LPPosition


def in_range_fraction(position: LPPosition, state: MarketState) -> float:
    """Return the fraction of the bar (in [0, 1]) the price spent in range.

    Uses the bar's ``high``/``low`` overlap with the position range when both are
    present; otherwise falls back to a close-only 1.0/0.0 verdict on ``price``.
    """
    high, low = state.high, state.low
    if high is None or low is None or high <= low:
        return 1.0 if position.is_in_range(state.price) else 0.0
    overlap = min(high, position.upper) - max(low, position.lower)
    if overlap <= 0.0:
        return 0.0
    return overlap / (high - low)


def accrue_fee(position: LPPosition, state: MarketState, fee_tier: float) -> float:
    """Return the fee (token1 units) earned by ``position`` over one step.

    Zero when the position is out of range for the whole bar. See the module
    docstring for the model and its limitations.
    """
    fraction = in_range_fraction(position, state)
    if fraction <= 0.0:
        return 0.0
    if state.active_liquidity is None or state.active_liquidity <= 0:
        share = 1.0
    else:
        share = position.liquidity / (state.active_liquidity + position.liquidity)
    return fee_tier * state.volume * share * fraction
