"""Unit tests for the simulation engine and fee model."""

from typing import Iterable, Iterator, List

import pytest

from clmm_bench import (
    DataSource,
    LPPosition,
    MarketState,
    PassiveStrategy,
    Pool,
    ResetStrategy,
    SimulationEngine,
    metrics,
)
from clmm_bench.core import v3_math


class ListSource(DataSource):
    """Deterministic test source backed by an in-memory state list."""

    def __init__(self, states: Iterable[MarketState]) -> None:
        self._states = list(states)

    def stream(self) -> Iterator[MarketState]:
        return iter(self._states)


def test_engine_validates_capital_and_cost_inputs():
    """Invalid constructor inputs should fail fast."""
    source = ListSource([MarketState(timestamp=0.0, price=100.0)])
    pool = Pool(fee_tier=0.003)

    for kwargs in (
        {"initial_capital": 0.0},
        {"rebalance_cost_pct": -0.1},
        {"rebalance_cost_pct": 1.0},
    ):
        try:
            SimulationEngine(source, PassiveStrategy(), pool, **kwargs)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for kwargs=%r" % (kwargs,))


def test_reset_strategy_triggers_single_rebalance_on_range_exit():
    """A reset strategy should rebalance exactly when price leaves its band."""
    states: List[MarketState] = [
        MarketState(timestamp=0.0, price=100.0, volume=0.0, active_liquidity=1_000.0),
        MarketState(timestamp=1.0, price=121.0, volume=0.0, active_liquidity=1_000.0),
        MarketState(timestamp=2.0, price=118.0, volume=0.0, active_liquidity=1_000.0),
    ]
    engine = SimulationEngine(
        ListSource(states),
        ResetStrategy(width=0.1),
        Pool(fee_tier=0.003),
        initial_capital=10_000.0,
    )

    records = engine.run()

    assert metrics.rebalance_count(records) == 1
    assert records[0].rebalanced is False
    assert records[1].rebalanced is True
    assert records[2].rebalanced is False


def test_rebalanced_position_does_not_earn_fees_from_completed_bar():
    """A close-triggered rebalance must not collect fees from the same bar."""
    states = [
        MarketState(timestamp=0.0, price=100.0, volume=0.0),
        MarketState(timestamp=1.0, price=121.0, volume=1_000.0),
        MarketState(timestamp=2.0, price=121.0, volume=1_000.0),
    ]
    engine = SimulationEngine(
        ListSource(states),
        ResetStrategy(width=0.1),
        Pool(fee_tier=0.003),
    )

    records = engine.run()

    assert records[1].rebalanced is True
    assert records[1].in_range is False
    assert records[1].accrued_fees == 0.0
    assert records[2].accrued_fees == 3.0


def test_rebalance_cost_is_recorded_explicitly():
    """The history should expose transaction costs instead of hiding them in value."""
    states = [
        MarketState(timestamp=0.0, price=100.0),
        MarketState(timestamp=1.0, price=121.0),
    ]
    records = SimulationEngine(
        ListSource(states),
        ResetStrategy(width=0.1),
        Pool(fee_tier=0.003),
        rebalance_cost_pct=0.01,
    ).run()

    assert records[0].rebalance_cost == 0.0
    assert records[1].rebalance_cost > 0.0
    assert metrics.rebalance_costs(records) == records[1].rebalance_cost


def test_rebalance_cost_scales_with_swap_size():
    """A tiny range shift costs far less than a naive full-value charge.

    The old model charged ``position_value * pct`` on every rebalance regardless of
    how much actually had to be traded; the swap-on-delta model charges only the
    swapped token value, so a small drift (which barely changes the composition)
    costs a small fraction of that.
    """
    # Price barely moves within the band, but the strategy recentres anyway.
    states = [
        MarketState(timestamp=0.0, price=100.0),
        MarketState(timestamp=1.0, price=101.0),
    ]
    records = SimulationEngine(
        ListSource(states),
        ResetStrategy(width=0.2, rebalance_threshold=0.005),  # recentre on small drift
        Pool(fee_tier=0.003),
        initial_capital=10_000.0,
        rebalance_cost_pct=0.01,
    ).run()

    rebalance = records[1]
    assert rebalance.rebalanced is True
    assert rebalance.rebalance_cost > 0.0
    # A 1% recentre swaps only a sliver: well under 20% of the naive full charge.
    naive_full = rebalance.position_value / (1 - 0.01) * 0.01  # approx pre-cost value * pct
    assert rebalance.rebalance_cost < 0.2 * naive_full


def test_fixed_gas_cost_charged_per_rebalance():
    """Gas is a flat per-rebalance charge, independent of swap size."""
    states = [
        MarketState(timestamp=0.0, price=100.0),
        MarketState(timestamp=1.0, price=121.0),  # exits the band -> one rebalance
    ]
    records = SimulationEngine(
        ListSource(states),
        ResetStrategy(width=0.1),
        Pool(fee_tier=0.003),
        initial_capital=10_000.0,
        rebalance_cost_pct=0.0,     # isolate gas: no swap cost
        rebalance_gas_cost=50.0,
    ).run()

    rebalance = records[1]
    assert rebalance.rebalanced is True
    assert rebalance.rebalance_cost == pytest.approx(50.0)  # pure gas


def test_uneconomic_rebalance_is_held_not_executed():
    """If gas exceeds the position value, the rebalance is skipped, not forced negative."""
    states = [
        MarketState(timestamp=0.0, price=100.0),
        MarketState(timestamp=1.0, price=121.0),  # would trigger a rebalance
    ]
    records = SimulationEngine(
        ListSource(states),
        ResetStrategy(width=0.1),
        Pool(fee_tier=0.003),
        initial_capital=10_000.0,
        rebalance_gas_cost=1e12,  # absurd gas: any rebalance is uneconomic
    ).run()

    rebalance = records[1]
    assert rebalance.rebalanced is False        # held, not executed
    assert rebalance.rebalance_cost == 0.0
    assert rebalance.position_value > 0.0        # no crash, no negative principal


def test_rebalance_conserves_value_minus_cost():
    """The close/reopen on a rebalance must conserve principal, less the cost.

    This guards against value leaking (or being created) in the rebalance path:
    the reopened position's value at the rebalance price must equal the old
    position's value there minus the charged transaction cost. Established in the
    reset -95.85% investigation (2026-07-12): the residual was ~1e-12 across all
    96 rebalances on real data, proving the -95.85% is genuine impermanent loss,
    not an accounting leak.
    """
    # The ratio-symmetric band opened at 100 for width 0.1 is [100/1.1, 110]; price
    # 121 exits it (> 110) -> exactly one rebalance.
    states = [
        MarketState(timestamp=0.0, price=100.0),
        MarketState(timestamp=1.0, price=100.0),
        MarketState(timestamp=2.0, price=121.0),
    ]
    capital = 10_000.0
    old_lower, old_upper = 100.0 / 1.1, 100.0 * 1.1
    l0 = v3_math.liquidity_for_value(capital, 100.0, old_lower, old_upper)
    old_value = v3_math.position_value(l0, 121.0, old_lower, old_upper)

    # Swap-on-delta cost: at 121 the old position is 100% token1 (a0_old = 0);
    # entering the recentred band [121/1.1, 121*1.1] requires *buying* a0_new of
    # token0, so only that swapped value is charged -- not the whole principal.
    new_lower, new_upper = 121.0 / 1.1, 121.0 * 1.1
    l_new = v3_math.liquidity_for_value(old_value, 121.0, new_lower, new_upper)
    a0_new, _ = v3_math.position_amounts(l_new, 121.0, new_lower, new_upper)
    swapped_value = a0_new * 121.0  # a0_old = 0 above the old range

    for cost_pct in (0.0, 0.001):
        records = SimulationEngine(
            ListSource(states),
            ResetStrategy(width=0.1),
            Pool(fee_tier=0.003),
            initial_capital=capital,
            rebalance_cost_pct=cost_pct,
        ).run()
        rebalance = records[2]
        expected_cost = swapped_value * cost_pct
        assert rebalance.rebalanced is True
        assert rebalance.rebalance_cost == pytest.approx(expected_cost)
        # The swap-on-delta cost is strictly less than the naive full-value charge.
        assert expected_cost < old_value * cost_pct or cost_pct == 0.0
        # No leak: reopened principal == old principal - cost (to float tolerance).
        assert rebalance.position_value == pytest.approx(old_value - expected_cost)
