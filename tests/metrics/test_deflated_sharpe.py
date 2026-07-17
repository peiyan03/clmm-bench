"""Tests for the Deflated Sharpe Ratio."""

import math

import pytest

from clmm_bench.analysis.metrics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    per_observation_sharpe,
    return_moments,
)


def test_return_moments_recover_known_shape():
    # Symmetric series: zero skew, and mean/std as expected.
    returns = [-2.0, -1.0, 0.0, 1.0, 2.0]
    mean, std, skew, kurt = return_moments(returns)
    assert mean == pytest.approx(0.0)
    assert std == pytest.approx(math.sqrt(2.0))     # population var = 10/5 = 2
    assert skew == pytest.approx(0.0)
    assert kurt == pytest.approx(1.7)               # platykurtic uniform-ish


def test_return_moments_require_two_points():
    with pytest.raises(ValueError):
        return_moments([1.0])


def test_expected_max_sharpe_grows_with_trials():
    # More trials searched -> higher expected maximum Sharpe under the null.
    low = expected_max_sharpe(5, sharpe_variance=0.04)
    high = expected_max_sharpe(50, sharpe_variance=0.04)
    assert 0.0 < low < high


def test_expected_max_sharpe_zero_without_spread():
    assert expected_max_sharpe(30, sharpe_variance=0.0) == 0.0
    with pytest.raises(ValueError):
        expected_max_sharpe(1, 0.04)


def test_dsr_high_when_edge_beats_selection_bar():
    # Strong, steady positive returns; trials barely dispersed -> low SR0 -> DSR ~ 1.
    returns = [0.01, 0.012, 0.009, 0.011, 0.010, 0.013, 0.008, 0.012] * 6
    estimates = [0.30, 0.31, 0.29, 0.30]     # tiny spread
    result = deflated_sharpe_ratio(returns, estimates)
    assert result.sharpe > 0.0
    assert result.dsr > 0.9


def test_dsr_falls_as_more_trials_are_searched():
    returns = [0.01, -0.005, 0.012, -0.003, 0.008, 0.004] * 10
    # Same winner Sharpe, but a wider/larger search raises the bar SR0 -> lower DSR.
    narrow = deflated_sharpe_ratio(returns, [0.10, 0.11, 0.09])
    wide = deflated_sharpe_ratio(returns, [0.10, 0.9, -0.7, 0.5, -0.5, 0.8, -0.6])
    assert wide.expected_max_sharpe > narrow.expected_max_sharpe
    assert wide.dsr < narrow.dsr


def test_dsr_is_one_half_when_sharpe_equals_expected_max():
    # Construct estimates whose expected-max equals the winner's Sharpe -> DSR = 0.5.
    returns = [0.02, -0.01, 0.015, -0.005, 0.01, 0.0] * 8
    sr = per_observation_sharpe(returns)
    # Solve sharpe_variance so that expected_max_sharpe(N, v) == sr.
    n = 6
    coeff = (1.0 - 0.5772156649015329) * _inv(1 - 1 / n) + 0.5772156649015329 * _inv(1 - 1 / (n * math.e))
    variance = (sr / coeff) ** 2
    estimates = _estimates_with_variance(n, variance)
    result = deflated_sharpe_ratio(returns, estimates)
    assert result.expected_max_sharpe == pytest.approx(sr, rel=1e-6)
    assert result.dsr == pytest.approx(0.5, abs=1e-6)


def test_dsr_requires_multiple_trials():
    with pytest.raises(ValueError):
        deflated_sharpe_ratio([0.01, 0.02, 0.01], [0.3])


def _inv(p: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


def _estimates_with_variance(n: int, variance: float):
    """Return ``n`` numbers with mean 0 and exact sample variance ``variance``."""
    # Two-point symmetric set repeated: values +/- d have sample variance
    # (n/(n-1)) * d^2, so pick d accordingly.
    d = math.sqrt(variance * (n - 1) / n)
    return [d if i % 2 == 0 else -d for i in range(n)]
