"""Tests for strategy parameter grids."""

import pytest

from clmm_bench import Pool, ResetStrategy, SyntheticGBMSource
from clmm_bench.analysis.evaluation import (
    as_strategy_specs,
    compare_strategies,
    default_reset_grid,
    relative_reset_grid,
    reset_strategy_grid,
)


def test_default_reset_grid_is_forty_live_configs():
    grid = default_reset_grid()
    assert len(grid) == 40
    assert len({config.name for config in grid}) == 40  # all distinct, no duplicates
    # Every non-exit config's threshold binds strictly before the range exits, so
    # none collapses onto its _exit twin (the R-5 dead-cell pattern is gone).
    for config in grid:
        threshold = config.params["rebalance_threshold"]
        if threshold is not None:
            width = config.params["width"]
            assert threshold < width / (1.0 + width)


def test_relative_reset_grid_rejects_out_of_range_fraction():
    with pytest.raises(ValueError):
        relative_reset_grid([0.1], [1.0])


def test_reset_strategy_grid_is_cartesian_product_with_stable_names():
    configs = reset_strategy_grid([0.05, 0.1], [None, 0.02])

    assert [config.name for config in configs] == [
        "reset_w0.050_exit",
        "reset_w0.050_t0.020",
        "reset_w0.100_exit",
        "reset_w0.100_t0.020",
    ]
    assert [config.params for config in configs] == [
        {"width": 0.05, "rebalance_threshold": None},
        {"width": 0.05, "rebalance_threshold": 0.02},
        {"width": 0.1, "rebalance_threshold": None},
        {"width": 0.1, "rebalance_threshold": 0.02},
    ]


def test_grid_factories_create_independent_reset_strategies():
    config = reset_strategy_grid([0.1], [0.02])[0]

    first = config.make_strategy()
    second = config.make_strategy()

    assert isinstance(first, ResetStrategy)
    assert isinstance(second, ResetStrategy)
    assert first is not second
    assert first.width == second.width == 0.1
    assert first.rebalance_threshold == second.rebalance_threshold == 0.02


def test_grid_configs_plug_into_compare_strategies():
    configs = reset_strategy_grid([0.1], [None, 0.02])
    results = compare_strategies(
        lambda: SyntheticGBMSource(s0=2_000.0, n_steps=25, seed=3),
        as_strategy_specs(configs),
        Pool(fee_tier=0.0005),
    )

    assert [result.name for result in results] == ["reset_w0.100_exit", "reset_w0.100_t0.020"]
    assert all(result.bars == 25 for result in results)


@pytest.mark.parametrize(
    "widths,thresholds",
    [
        ([], [None]),
        ([0.1], []),
        ([0.0], [None]),
        ([1.0], [None]),
        ([0.1], [0.0]),
        ([0.1], [-0.01]),
    ],
)
def test_reset_strategy_grid_validates_inputs(widths, thresholds):
    with pytest.raises(ValueError):
        reset_strategy_grid(widths, thresholds)
