"""Tests for walk-forward selection."""

from typing import Iterable, Iterator

import pytest

from clmm_bench import DataSource, MarketState, Pool
from clmm_bench.analysis.evaluation import make_walk_forward_folds, reset_strategy_grid, walk_forward_select


class ListSource(DataSource):
    def __init__(self, states: Iterable[MarketState]) -> None:
        self._states = list(states)

    def stream(self) -> Iterator[MarketState]:
        return iter(self._states)


def _source_factory(start: str, end: str) -> DataSource:
    # Different windows return different deterministic paths, proving the fold
    # windows are passed through. The engine only needs ordered MarketStates.
    base = 2_000.0 if start < "2026-07" else 1_500.0
    return ListSource(
        [
            MarketState(timestamp=0.0, price=base, volume=100_000.0, active_liquidity=1_000_000.0),
            MarketState(timestamp=1.0, price=base * 1.01, volume=100_000.0, active_liquidity=1_000_000.0),
            MarketState(timestamp=2.0, price=base * 0.99, volume=100_000.0, active_liquidity=1_000_000.0),
        ]
    )


def test_make_walk_forward_folds_builds_rolling_month_windows():
    folds = make_walk_forward_folds(
        "2026-01-15",
        "2026-12-01",
        train_months=3,
        test_months=2,
        step_months=2,
    )

    assert folds[0].train_start == "2026-01-01T00:00:00Z"
    assert folds[0].train_end == "2026-04-01T00:00:00Z"
    assert folds[0].test_start == "2026-04-01T00:00:00Z"
    assert folds[0].test_end == "2026-06-01T00:00:00Z"
    assert folds[1].train_start == "2026-03-01T00:00:00Z"


def test_walk_forward_select_returns_train_winner_and_test_result():
    configs = reset_strategy_grid([0.05, 0.1], [None])
    folds = make_walk_forward_folds(
        "2026-01-01",
        "2026-07-01",
        train_months=3,
        test_months=2,
        step_months=3,
    )

    rows = walk_forward_select(
        _source_factory,
        configs,
        Pool(fee_tier=0.0005),
        folds,
        objective="total_return",
    )

    assert len(rows) == 1
    assert rows[0].selected_train.config in configs
    assert rows[0].selected_test.config is rows[0].selected_train.config
    assert len(rows[0].train_results) == len(configs)


def test_walk_forward_validation_errors():
    with pytest.raises(ValueError):
        make_walk_forward_folds("2026-01-01", "2026-02-01", train_months=0)
    with pytest.raises(ValueError):
        make_walk_forward_folds("2026-02-01", "2026-01-01")
    with pytest.raises(ValueError):
        make_walk_forward_folds("2026-01-01", "2026-02-01", train_months=3)

    configs = reset_strategy_grid([0.1], [None])
    with pytest.raises(ValueError):
        walk_forward_select(_source_factory, configs, Pool(fee_tier=0.0005), [])
