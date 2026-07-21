"""Tests for the comparison table formatter (stdlib only, no matplotlib)."""

from clmm_bench import PassiveStrategy, Pool, SyntheticGBMSource
from clmm_bench.analysis.evaluation import compare_strategies
from clmm_bench.analysis.reporting import comparison_table


def _results():
    return compare_strategies(
        lambda: SyntheticGBMSource(s0=2000.0, n_steps=100, seed=2),
        [
            ("passive_wide", lambda: PassiveStrategy(width=0.5)),
            ("passive_narrow", lambda: PassiveStrategy(width=0.1)),
        ],
        Pool(fee_tier=0.0005),
    )


def test_table_has_strategy_columns_and_metric_rows():
    table = comparison_table(_results())
    assert "passive_wide" in table and "passive_narrow" in table
    # total_return leads the panel (the honest headline), plus risk metrics present.
    assert "total_return" in table
    assert "sharpe_ratio" in table
    assert table.splitlines()[0].lstrip().startswith("| metric")


def test_floats_shown_at_four_decimal_places():
    table = comparison_table(_results())
    total_row = next(line for line in table.splitlines() if line.lstrip().startswith("| total_return"))
    # each numeric cell should carry exactly 4 decimals
    numbers = [cell.strip() for cell in total_row.split("|")[2:-1]]
    assert all(len(cell.split(".")[-1]) == 4 for cell in numbers)


def test_empty_results():
    assert comparison_table([]) == "(no results)"
