"""Tests for config evaluation and selection."""

import pytest

from clmm_bench import Pool, SyntheticGBMSource
from clmm_bench.evaluation import evaluate_configs, reset_strategy_grid, select_best


def _source():
    return SyntheticGBMSource(s0=2_000.0, n_steps=50, seed=4)


def test_evaluate_configs_preserves_config_params_and_results():
    configs = reset_strategy_grid([0.1], [None, 0.02])

    rows = evaluate_configs(_source, configs, Pool(fee_tier=0.0005))

    assert [row.config.name for row in rows] == ["reset_w0.100_exit", "reset_w0.100_t0.020"]
    assert [row.result.name for row in rows] == ["reset_w0.100_exit", "reset_w0.100_t0.020"]
    assert rows[0].config.params["width"] == 0.1


def test_select_best_uses_numeric_objective():
    configs = reset_strategy_grid([0.05, 0.1], [None])
    rows = evaluate_configs(_source, configs, Pool(fee_tier=0.0005))

    best = select_best(rows, objective="total_return")
    worst = select_best(rows, objective="total_return", higher_is_better=False)

    assert best.result.total_return >= worst.result.total_return


def test_selection_validates_inputs():
    with pytest.raises(ValueError):
        evaluate_configs(_source, [], Pool(fee_tier=0.0005))

    configs = reset_strategy_grid([0.1], [None])
    rows = evaluate_configs(_source, configs, Pool(fee_tier=0.0005))
    with pytest.raises(ValueError):
        select_best([], objective="total_return")
    with pytest.raises(ValueError):
        select_best(rows, objective="does_not_exist")
    with pytest.raises(ValueError):
        select_best(rows, objective="name")
