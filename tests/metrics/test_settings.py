"""Tests for the metrics frequency registry and dataset-name factory."""

import math

import pytest

from clmm_bench import metrics


def test_periods_per_year_known_frequencies():
    assert metrics.periods_per_year("hour") == 8760
    assert metrics.periods_per_year("day") == 365
    assert metrics.periods_per_year("minute") == 525_600
    assert metrics.periods_per_year("month") == 12
    assert math.isclose(metrics.periods_per_year("week"), 365 / 7)


def test_normalise_frequency_resolves_aliases():
    assert metrics.normalise_frequency("1h") == "hour"
    assert metrics.normalise_frequency("daily") == "day"
    assert metrics.normalise_frequency("MIN") == "minute"  # case-insensitive
    assert metrics.normalise_frequency(" Weekly ") == "week"  # trims + lowers
    assert metrics.normalise_frequency("monthly") == "month"
    assert metrics.normalise_frequency("mo") == "month"


def test_unknown_frequency_fails_loud():
    with pytest.raises(ValueError):
        metrics.normalise_frequency("fortnight")


def test_bare_m_is_rejected_to_avoid_minute_month_ambiguity():
    # 'm'/'M' are deliberately unmapped: minute must be 'min', month must be 'mo'.
    with pytest.raises(ValueError):
        metrics.normalise_frequency("m")
    with pytest.raises(ValueError):
        metrics.normalise_frequency("M")


def test_periods_per_year_from_dataset_reads_trailing_token():
    assert metrics.periods_per_year_from_dataset("usdc_weth_005_hour.parquet") == 8760
    assert metrics.periods_per_year_from_dataset("data/usdc_weth_005_day.parquet") == 365
    # a full path with directories still resolves the trailing granularity token
    assert metrics.periods_per_year_from_dataset("/tmp/x/eth_usdc_030_minute.parquet") == 525_600


def test_parse_dataset_name_splits_pool_and_frequency():
    pool_key, freq = metrics.parse_dataset_name("usdc_weth_005_hour.parquet")
    assert pool_key == "usdc_weth_005"
    assert freq == "hour"


def test_dataset_name_with_bad_granularity_raises():
    with pytest.raises(ValueError):
        metrics.periods_per_year_from_dataset("usdc_weth_005_hourly_typo.parquet")


def test_hourly_constant_backwards_compatible():
    assert metrics.HOURLY_PERIODS_PER_YEAR == 8760
