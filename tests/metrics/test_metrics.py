"""Tests for performance-metric definitions."""

import math

from clmm_bench import StepRecord, metrics


def _record(
    position_value: float,
    hodl_value: float,
    rebalance_cost: float = 0.0,
    *,
    accrued_fees: float = 0.0,
    total_value: float = 0.0,
    in_range: bool = True,
    in_range_fraction: float = None,
    timestamp: float = 0.0,
) -> StepRecord:
    if in_range_fraction is None:
        in_range_fraction = 1.0 if in_range else 0.0
    return StepRecord(
        timestamp=timestamp,
        price=100.0,
        in_range=in_range,
        in_range_fraction=in_range_fraction,
        position_value=position_value,
        accrued_fees=accrued_fees,
        total_value=position_value + accrued_fees if total_value is None else total_value,
        hodl_value=hodl_value,
        rebalanced=rebalance_cost > 0,
        rebalance_cost=rebalance_cost,
    )


def _wealth_path(values):
    """Records carrying a given total_value series (other fields irrelevant here)."""
    return [_record(v, 100.0, total_value=v, timestamp=float(i)) for i, v in enumerate(values)]


def test_impermanent_loss_vs_hodl():
    """Impermanent loss compares LP principal (excl. fees) with the HODL baseline."""
    assert math.isclose(metrics.impermanent_loss([_record(90.0, 100.0)]), -0.1)


def test_rebalance_costs_sum_history():
    """Explicit transaction costs should be additive across records."""
    assert metrics.rebalance_costs([_record(100.0, 100.0, 1.0), _record(99.0, 100.0, 2.0)]) == 3.0


def test_out_of_range_time_is_complement_of_in_range():
    records = [_record(100.0, 100.0, in_range=True), _record(100.0, 100.0, in_range=False)]
    assert math.isclose(metrics.out_of_range_time(records), 0.5)
    assert math.isclose(metrics.out_of_range_time(records) + metrics.time_in_range(records), 1.0)


def test_time_in_range_follows_intra_bar_fraction_not_close():
    """A bar whose close is out of range but which was partly in range counts partly.

    This keeps the metric consistent with the intra-bar fee model, which credits the
    same fraction (a close-only count would score this bar a flat zero).
    """
    records = [
        _record(100.0, 100.0, in_range=True),                       # fully in -> 1.0
        _record(100.0, 100.0, in_range=False, in_range_fraction=0.25),  # close out, 25% in
    ]
    assert math.isclose(metrics.time_in_range(records), (1.0 + 0.25) / 2)


def test_capital_efficiency_is_fee_yield_on_capital():
    records = [_record(100.0, 100.0, accrued_fees=250.0)]
    assert math.isclose(metrics.capital_efficiency(records, 10_000.0), 0.025)
    assert metrics.capital_efficiency(records, 0.0) == 0.0


def test_rebalance_frequency_annualises_count():
    # 2 rebalances over 4 hourly bars -> 0.5 per bar -> * 8760 bars/yr.
    records = [
        _record(100.0, 100.0, 1.0),
        _record(100.0, 100.0),
        _record(100.0, 100.0, 1.0),
        _record(100.0, 100.0),
    ]
    assert math.isclose(metrics.rebalance_frequency(records), 0.5 * metrics.HOURLY_PERIODS_PER_YEAR)


def test_max_drawdown_worst_peak_to_trough():
    # peak 120 -> trough 60 is the worst: 60/120 - 1 = -0.5.
    records = _wealth_path([100.0, 120.0, 60.0, 90.0])
    assert math.isclose(metrics.max_drawdown(records), -0.5)


def test_max_drawdown_zero_when_monotonic_up():
    assert metrics.max_drawdown(_wealth_path([100.0, 110.0, 120.0])) == 0.0


def test_volatility_zero_for_constant_returns():
    # Doubling each step -> returns are exactly 1.0 -> zero dispersion.
    records = _wealth_path([100.0, 200.0, 400.0, 800.0])
    assert metrics.volatility(records) == 0.0


def test_sharpe_zero_for_constant_returns_positive_for_mixed():
    # Exactly-constant returns -> zero volatility -> Sharpe guarded to 0.0.
    steady = _wealth_path([100.0, 200.0, 400.0, 800.0])
    assert metrics.sharpe_ratio(steady) == 0.0
    # Mixed returns with positive mean -> positive Sharpe.
    mixed = _wealth_path([100.0, 110.0, 105.0, 120.0])
    assert metrics.sharpe_ratio(mixed) > 0.0


def test_sortino_only_penalises_downside():
    mixed = _wealth_path([100.0, 110.0, 105.0, 120.0])
    # Sortino uses downside deviation (<= full stdev), so >= Sharpe for the same series.
    assert metrics.sortino_ratio(mixed) >= metrics.sharpe_ratio(mixed) > 0.0


def test_pnl_decomposition_reconciles_to_total_return():
    # principal 8000 (from 10000), 500 fees, 120 costs.
    records = [
        _record(10_000.0, 10_000.0, accrued_fees=0.0, total_value=10_000.0),
        _record(8_000.0, 10_000.0, 120.0, accrued_fees=500.0, total_value=8_500.0),
    ]
    d = metrics.pnl_decomposition(records, 10_000.0)
    assert math.isclose(d.fee_income, 500.0)
    assert math.isclose(d.rebalance_costs, 120.0)
    # divergence = principal_change + costs = (8000 - 10000) + 120 = -1880.
    assert math.isclose(d.divergence_loss, -1880.0)
    # reconciliation: fees + divergence - costs == wealth change.
    wealth_change = 8_500.0 - 10_000.0
    assert math.isclose(d.fee_income + d.divergence_loss - d.rebalance_costs, wealth_change)
    assert math.isclose(d.net_return, metrics.total_return(records, 10_000.0))
