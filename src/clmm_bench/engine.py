"""Discrete-time, event-driven simulation engine.

Each ``MarketState`` is treated as the close of the bar whose volume it reports.
The engine ties the pieces together as follows:

1. opens the initial position at the first observed state;
2. on later states, accrues the bar's fees to the position held during that bar;
3. asks the strategy whether to rebalance at the bar close and, if requested,
   redeploys the principal into the new range;
4. records a closing snapshot for the metrics layer.

This ordering prevents a strategy from using a bar's closing price to rebalance
and then earning fees from that same already-completed bar.

Fee model (the key assumption)
------------------------------
Fees are attributed with a simple linear *liquidity-share* model::

    fee_step = fee_tier * volume * (L / (active_liquidity + L))

``active_liquidity`` is the existing pool liquidity before adding the simulated
position. If it is unavailable, the position is assumed to capture the full
``fee_tier * volume`` while in range. Fee eligibility is evaluated from one
representative bar price, so partial in-range time within a bar is not modelled.
This intentionally simple assumption is isolated in :func:`accrue_fee`.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from . import v3_math
from .data import DataSource
from .market import MarketState
from .pool import Pool
from .position import LPPosition
from .strategy import Strategy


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


@dataclass
class StepRecord:
    """One row of simulation history (all monetary values in token1 units).

    Attributes
    ----------
    timestamp, price:
        Copied from the market state for this step.
    in_range:
        Whether the position held during this bar was in range. On the first
        record, whether the newly opened position is in range.
    position_value:
        Value of the position principal (excludes fees).
    accrued_fees:
        Cumulative fees earned up to and including this step.
    total_value:
        ``position_value + accrued_fees`` -- the LP's total wealth.
    hodl_value:
        Value of the initial deposit if simply held (the IL baseline).
    rebalanced:
        Whether a rebalance happened this step.
    rebalance_cost:
        Cost charged at this bar close, in token1 units.
    """

    timestamp: float
    price: float
    in_range: bool
    position_value: float
    accrued_fees: float
    total_value: float
    hodl_value: float
    rebalanced: bool
    rebalance_cost: float


class SimulationEngine:
    """Event-driven backtester for one strategy on one data source."""

    def __init__(
        self,
        data_source: DataSource,
        strategy: Strategy,
        pool: Pool,
        initial_capital: float = 10_000.0,
        rebalance_cost_pct: float = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        data_source:
            Provides the :class:`MarketState` stream.
        strategy:
            Decides ranges (see :class:`Strategy`).
        pool:
            Supplies the fee tier.
        initial_capital:
            Starting capital in token1 units.
        rebalance_cost_pct:
            Transaction cost charged on each rebalance, as a fraction of the
            position's current value.
        """
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not 0.0 <= rebalance_cost_pct < 1.0:
            raise ValueError("rebalance_cost_pct must lie in [0, 1)")

        self.data_source = data_source
        self.strategy = strategy
        self.pool = pool
        self.initial_capital = initial_capital
        self.rebalance_cost_pct = rebalance_cost_pct

    def _open_position(self, capital: float, price: float, lower: float, upper: float) -> LPPosition:
        """Create a position that consumes ``capital`` at ``price`` over the range."""
        liquidity = v3_math.liquidity_for_value(capital, price, lower, upper)
        return LPPosition(lower=lower, upper=upper, liquidity=liquidity)

    def run(self) -> List[StepRecord]:
        """Run the simulation and return the per-step history."""
        records: List[StepRecord] = []
        position: Optional[LPPosition] = None
        cumulative_fees = 0.0
        # Initial deposit composition, fixed for the HODL (impermanent-loss) baseline.
        hodl_amount0 = 0.0
        hodl_amount1 = 0.0

        for state in self.data_source:
            if position is None:
                # The first observed state establishes the opening position.
                # Its reported bar occurred before the strategy was deployed,
                # so no fee is accrued on this record.
                lower, upper = self.strategy.initial_range(state)
                position = self._open_position(self.initial_capital, state.price, lower, upper)
                hodl_amount0, hodl_amount1 = position.amounts(state.price)
                rebalanced = False
                rebalance_cost = 0.0
                in_range = position.is_in_range(state.price)
            else:
                # Fees belong to the position held during the completed bar.
                in_range = position.is_in_range(state.price)
                cumulative_fees += accrue_fee(position, state, self.pool.fee_tier)

                # A decision made from the closing state takes effect afterward.
                new_range: Optional[Tuple[float, float]] = self.strategy.rebalance(state, position)
                rebalanced = new_range is not None
                rebalance_cost = 0.0
                if rebalanced:
                    # Redeploy the current principal, less the transaction cost,
                    # into the new range. Accrued fees are kept aside (not
                    # redeployed) so they are never destroyed by a rebalance.
                    principal_before_cost = position.value(state.price)
                    rebalance_cost = principal_before_cost * self.rebalance_cost_pct
                    principal = principal_before_cost - rebalance_cost
                    position = self._open_position(principal, state.price, *new_range)

            # Record the closing position after any rebalance.
            position_value = position.value(state.price)
            hodl_value = hodl_amount0 * state.price + hodl_amount1
            records.append(
                StepRecord(
                    timestamp=state.timestamp,
                    price=state.price,
                    in_range=in_range,
                    position_value=position_value,
                    accrued_fees=cumulative_fees,
                    total_value=position_value + cumulative_fees,
                    hodl_value=hodl_value,
                    rebalanced=rebalanced,
                    rebalance_cost=rebalance_cost,
                )
            )

        return records
