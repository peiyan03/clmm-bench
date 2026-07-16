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

Fee accrual is delegated to :func:`clmm_bench.system.engine.fees.accrue_fee`; see that
module for the fee model (a linear liquidity-share approximation) and its
limitations.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from ...core import v3_math
from ...core.pool import Pool
from ...core.position import LPPosition
from ...data import DataSource
from ..strategies import Strategy
from .fees import accrue_fee, in_range_fraction


@dataclass
class StepRecord:
    """One row of simulation history (all monetary values in token1 units).

    Attributes
    ----------
    timestamp, price:
        Copied from the market state for this step.
    in_range:
        Whether the position held during this bar was in range **at the close**.
        On the first record, whether the newly opened position is in range.
    in_range_fraction:
        Fraction of the bar (in [0, 1]) the position spent in range -- the same
        intra-bar overlap the fee model credits. Equals ``1.0``/``0.0`` for a
        close-only bar (no high/low). Drives the time-in-range and predictable-loss
        metrics so they stay consistent with fee eligibility.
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
    in_range_fraction: float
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
        rebalance_gas_cost: float = 0.0,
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
            Swap cost charged on each rebalance, as a fraction of the token value
            that must be **swapped** to reach the new range's composition (not of
            the whole position). See :meth:`_rebalance_cost`.
        rebalance_gas_cost:
            Fixed cost charged per rebalance, in token1 units, independent of swap
            size (the transaction's gas). This is the counterweight to the
            swap-on-delta model: it makes frequent recentering on tiny drifts
            costly, as it is on-chain. **Denominated in token1**, so for a
            WETH-numeraire pool (e.g. WBTC/WETH) it is in WETH, not USD.
        """
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not 0.0 <= rebalance_cost_pct < 1.0:
            raise ValueError("rebalance_cost_pct must lie in [0, 1)")
        if rebalance_gas_cost < 0.0:
            raise ValueError("rebalance_gas_cost must be non-negative")

        self.data_source = data_source
        self.strategy = strategy
        self.pool = pool
        self.initial_capital = initial_capital
        self.rebalance_cost_pct = rebalance_cost_pct
        self.rebalance_gas_cost = rebalance_gas_cost

    def _open_position(self, capital: float, price: float, lower: float, upper: float) -> LPPosition:
        """Create a position that consumes ``capital`` at ``price`` over the range."""
        liquidity = v3_math.liquidity_for_value(capital, price, lower, upper)
        return LPPosition(lower=lower, upper=upper, liquidity=liquidity)

    def _rebalance_cost(
        self,
        position: LPPosition,
        principal: float,
        price: float,
        new_range: Tuple[float, float],
    ) -> float:
        """Transaction cost of moving ``position`` into ``new_range`` at ``price``.

        Two components:

        * a **swap cost** on the token value that actually has to be swapped to hit
          the new composition -- not on the whole principal. A small range shift
          trades little; a full flip (position was all one token, the new range on
          the other side) trades ~everything and costs ``principal * pct``.
        * a fixed **gas cost** per rebalance, independent of swap size.

        Computed on the pre-cost principal (the cost is second-order).
        """
        swap_cost = 0.0
        if self.rebalance_cost_pct > 0.0:
            target = self._open_position(principal, price, *new_range)
            amount0_before, _ = position.amounts(price)
            amount0_after, _ = target.amounts(price)
            swapped_value = abs(amount0_after - amount0_before) * price
            swap_cost = swapped_value * self.rebalance_cost_pct
        return swap_cost + self.rebalance_gas_cost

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
                bar_in_range_fraction = in_range_fraction(position, state)
            else:
                # Fees belong to the position held during the completed bar.
                in_range = position.is_in_range(state.price)
                bar_in_range_fraction = in_range_fraction(position, state)
                cumulative_fees += accrue_fee(position, state, self.pool.fee_tier)

                # A decision made from the closing state takes effect afterward.
                new_range: Optional[Tuple[float, float]] = self.strategy.rebalance(state, position)
                rebalanced = new_range is not None
                rebalance_cost = 0.0
                # Narrow on new_range itself (not the bool) so the unpack below is
                # type-safe, the type checker can't see that ``rebalanced`` implies
                # ``new_range is not None``.
                if new_range is not None:
                    # Redeploy the current principal, less the transaction cost,
                    # into the new range. Accrued fees are kept aside (not
                    # redeployed) so they are never destroyed by a rebalance.
                    principal_before_cost = position.value(state.price)
                    rebalance_cost = self._rebalance_cost(
                        position, principal_before_cost, state.price, new_range
                    )
                    if rebalance_cost >= principal_before_cost:
                        # Uneconomic: the position is worth less than the cost to
                        # move it (a near-worthless position facing fixed gas). Hold
                        # it and charge nothing.
                        rebalanced = False
                        rebalance_cost = 0.0
                    else:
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
                    in_range_fraction=bar_in_range_fraction,
                    position_value=position_value,
                    accrued_fees=cumulative_fees,
                    total_value=position_value + cumulative_fees,
                    hodl_value=hodl_value,
                    rebalanced=rebalanced,
                    rebalance_cost=rebalance_cost,
                )
            )

        return records
