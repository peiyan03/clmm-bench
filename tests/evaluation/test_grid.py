"""Tests for strategy parameter grids."""

import pytest

from clmm_bench import Pool, ResetStrategy, SyntheticGBMSource
from clmm_bench.analysis.evaluation import (
    StrategyConfig,
    as_strategy_specs,
    compare_strategies,
    default_reset_grid,
    passive_baseline_grid,
    relative_reset_grid,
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


def test_width_property_narrows_the_optional_params_mapping():
    # params is Optional[float] only because _exit configs carry threshold=None;
    # width is never None, so .width hands call sites a plain float instead of an
    # unchecked float(params["width"]).
    for config in list(default_reset_grid()) + list(passive_baseline_grid()):
        assert isinstance(config.width, float)
        assert config.width == config.params["width"]


def test_width_property_rejects_a_config_built_without_a_width():
    orphan = StrategyConfig(name="no_width", params={"width": None}, make_strategy=lambda: None)
    with pytest.raises(ValueError, match="no_width"):
        orphan.width


def test_relative_reset_grid_rejects_out_of_range_fraction():
    with pytest.raises(ValueError):
        relative_reset_grid([0.1], [1.0])


def test_relative_reset_grid_is_cartesian_product_with_stable_names():
    configs = relative_reset_grid([0.05, 0.1], [None, 0.4])

    assert [config.name for config in configs] == [
        "reset_w0.050_exit",
        "reset_w0.050_f0.400",
        "reset_w0.100_exit",
        "reset_w0.100_f0.400",
    ]
    # The threshold is a fraction of the exit distance w/(1+w), so the same
    # fraction means the same thing at every width.
    assert [config.params["threshold_frac"] for config in configs] == [None, 0.4, None, 0.4]
    assert configs[1].params["rebalance_threshold"] == pytest.approx(0.4 * 0.05 / 1.05)
    assert configs[3].params["rebalance_threshold"] == pytest.approx(0.4 * 0.10 / 1.10)


def test_grid_factories_create_independent_reset_strategies():
    config = relative_reset_grid([0.1], [0.4])[0]

    first = config.make_strategy()
    second = config.make_strategy()

    assert isinstance(first, ResetStrategy)
    assert isinstance(second, ResetStrategy)
    assert first is not second
    assert first.width == second.width == 0.1
    assert first.rebalance_threshold == second.rebalance_threshold == pytest.approx(0.4 * 0.1 / 1.1)


def test_grid_configs_plug_into_compare_strategies():
    configs = relative_reset_grid([0.1], [None, 0.4])
    results = compare_strategies(
        lambda: SyntheticGBMSource(s0=2_000.0, n_steps=25, seed=3),
        as_strategy_specs(configs),
        Pool(fee_tier=0.0005),
    )

    assert [result.name for result in results] == ["reset_w0.100_exit", "reset_w0.100_f0.400"]
    assert all(result.bars == 25 for result in results)


@pytest.mark.parametrize(
    "widths,fracs",
    [
        ([], [None]),
        ([0.1], []),
        ([0.0], [None]),
        ([1.0], [None]),
        ([0.1], [0.0]),
        ([0.1], [1.0]),
        ([0.1], [-0.01]),
    ],
)
def test_relative_reset_grid_validates_inputs(widths, fracs):
    with pytest.raises(ValueError):
        relative_reset_grid(widths, fracs)
