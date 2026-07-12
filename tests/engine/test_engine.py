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
    accrue_fee,
    metrics,
)
from clmm_bench.core import v3_math


class ListSource(DataSource):
    """Deterministic test source backed by an in-memory state list."""

    def __init__(self, states: Iterable[MarketState]) -> None:
        self._states = list(states)

    def stream(self) -> Iterator[MarketState]:
        return iter(self._states)


def test_accrue_fee_zero_out_of_range():
    """Out-of-range positions should not earn fees."""
    position = LPPosition(lower=100.0, upper=110.0, liquidity=10.0)
    state = MarketState(timestamp=0.0, price=120.0, volume=1_000.0, active_liquidity=100.0)
    assert accrue_fee(position, state, fee_tier=0.003) == 0.0


def test_accrue_fee_is_capped_at_full_pool_fees():
    """Simulated liquidity must be included in total post-deployment liquidity."""
    position = LPPosition(lower=100.0, upper=200.0, liquidity=10.0)
    state = MarketState(timestamp=0.0, price=150.0, volume=1_000.0, active_liquidity=5.0)
    assert accrue_fee(position, state, fee_tier=0.003) == 2.0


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


def test_rebalance_conserves_value_minus_cost():
    """The close/reopen on a rebalance must conserve principal, less the cost.

    This guards against value leaking (or being created) in the rebalance path:
    the reopened position's value at the rebalance price must equal the old
    position's value there minus the charged transaction cost. Established in the
    reset -95.85% investigation (2026-07-12): the residual was ~1e-12 across all
    96 rebalances on real data, proving the -95.85% is genuine impermanent loss,
    not an accounting leak.
    """
    # Price 121 exits the reset band [90, 110] opened at 100 -> exactly one rebalance.
    states = [
        MarketState(timestamp=0.0, price=100.0),
        MarketState(timestamp=1.0, price=100.0),
        MarketState(timestamp=2.0, price=121.0),
    ]
    capital = 10_000.0
    # Independently value the old position (opened at 100 over [90, 110]) at 121.
    l0 = v3_math.liquidity_for_value(capital, 100.0, 90.0, 110.0)
    old_value = v3_math.position_value(l0, 121.0, 90.0, 110.0)

    for cost_pct in (0.0, 0.001):
        records = SimulationEngine(
            ListSource(states),
            ResetStrategy(width=0.1),
            Pool(fee_tier=0.003),
            initial_capital=capital,
            rebalance_cost_pct=cost_pct,
        ).run()
        rebalance = records[2]
        expected_cost = old_value * cost_pct
        assert rebalance.rebalanced is True
        assert rebalance.rebalance_cost == pytest.approx(expected_cost)
        # No leak: reopened principal == old principal - cost (to float tolerance).
        assert rebalance.position_value == pytest.approx(old_value - expected_cost)
