"""Tests for the multi-strategy comparison harness (synthetic source, no network)."""

import pytest

from clmm_bench import PassiveStrategy, Pool, ResetStrategy, SyntheticGBMSource
from clmm_bench.analysis.evaluation import StrategyResult, compare_strategies


def _source():
    return SyntheticGBMSource(s0=2000.0, sigma=0.02, n_steps=200, seed=1)


def test_one_result_per_strategy_with_full_panel():
    strategies = [
        ("passive", lambda: PassiveStrategy(width=0.5)),
        ("reset", lambda: ResetStrategy(width=0.1)),
    ]
    results = compare_strategies(_source, strategies, Pool(fee_tier=0.0005))
    assert [r.name for r in results] == ["passive", "reset"]
    assert all(isinstance(r, StrategyResult) for r in results)
    assert all(r.bars == 200 for r in results)


def test_pnl_decomposition_reconciles_to_total_return():
    results = compare_strategies(
        _source, [("reset", lambda: ResetStrategy(width=0.1))], Pool(fee_tier=0.0005)
    )
    r = results[0]
    assert abs(r.pnl.net_return - r.total_return) < 1e-9


def test_fresh_source_per_strategy():
    # If the source were shared, the second strategy would see an exhausted stream.
    results = compare_strategies(
        _source,
        [("a", lambda: PassiveStrategy(width=0.5)), ("b", lambda: PassiveStrategy(width=0.5))],
        Pool(fee_tier=0.0005),
    )
    assert results[0].bars == results[1].bars == 200


def test_empty_source_raises():
    empty = lambda: SyntheticGBMSource(s0=2000.0, n_steps=0, seed=1)
    with pytest.raises(ValueError):
        compare_strategies(empty, [("x", lambda: PassiveStrategy())], Pool(fee_tier=0.0005))
