"""Tests for the synthetic GBM data source."""

import pytest

from clmm_bench import SyntheticGBMSource


def test_synthetic_source_is_seed_deterministic():
    first = list(SyntheticGBMSource(n_steps=5, seed=42))
    second = list(SyntheticGBMSource(n_steps=5, seed=42))

    assert [state.price for state in first] == [state.price for state in second]
    assert [state.timestamp for state in first] == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_synthetic_source_first_bar_uses_initial_price_and_constant_fields():
    states = list(
        SyntheticGBMSource(
            s0=123.0,
            n_steps=3,
            volume=456.0,
            active_liquidity=789.0,
            seed=1,
        )
    )

    assert states[0].price == 123.0
    assert all(state.volume == 456.0 for state in states)
    assert all(state.active_liquidity == 789.0 for state in states)


def test_synthetic_source_allows_empty_stream():
    assert list(SyntheticGBMSource(n_steps=0)) == []


def test_synthetic_source_validates_inputs():
    invalid_kwargs = [
        {"s0": 0.0},
        {"sigma": -0.1},
        {"n_steps": -1},
        {"volume": -1.0},
        {"active_liquidity": -1.0},
    ]

    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError):
            SyntheticGBMSource(**kwargs)
