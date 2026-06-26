"""Fee accrual model for the simulation engine.

Fees are attributed with a simple linear *liquidity-share* model::

    fee_step = fee_tier * volume * (L / (active_liquidity + L))

``active_liquidity`` is the existing pool liquidity before adding the simulated
position. If it is unavailable, the position is assumed to capture the full
``fee_tier * volume`` while in range. Fee eligibility is evaluated from one
representative bar price, so partial in-range time within a bar is not modelled.

This intentionally simple assumption is isolated here so it can be refined -- and
sensitivity-tested against bar granularity -- without touching the engine loop.
"""

from ..core.market import MarketState
from ..core.position import LPPosition


def accrue_fee(position: LPPosition, state: MarketState, fee_tier: float) -> float:
    """Return the fee (token1 units) earned by ``position`` over one step.

    Zero when the position is out of range. See the module docstring for the
    model and its limitations.
    """
    if not position.is_in_range(state.price):
        return 0.0
    if state.active_liquidity is None or state.active_liquidity <= 0:
        share = 1.0
    else:
        share = position.liquidity / (state.active_liquidity + position.liquidity)
    return fee_tier * state.volume * share
