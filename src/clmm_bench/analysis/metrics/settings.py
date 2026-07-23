"""Annualisation constants: bars per year for each data frequency."""

from pathlib import Path

# Bars per year for each supported frequency. Sub-day units use the 24/7/365
# crypto convention (calendar time)
FREQUENCY_PERIODS_PER_YEAR = {
    "minute": 60 * 24 * 365,  # 525600
    "hour": 24 * 365,         # 8760
    "day": 365,
    "week": 365 / 7,          # ~52.142857
    "month": 12,
}

# Accepted granularity tokens / aliases -> canonical frequency name.
FREQUENCY_ALIASES = {
    "min": "minute", "minute": "minute", "minutely": "minute",
    "h": "hour", "hr": "hour", "hour": "hour", "hourly": "hour", "1h": "hour",
    "d": "day", "day": "day", "daily": "day", "1d": "day",
    "w": "week", "wk": "week", "week": "week", "weekly": "week", "1w": "week",
    "mo": "month", "mon": "month", "month": "month", "monthly": "month",
}

# Default period count for the annualised metrics (the hourly dataset).
HOURLY_PERIODS_PER_YEAR = FREQUENCY_PERIODS_PER_YEAR["hour"]


def normalise_frequency(token: str) -> str:
    key = token.strip().lower()
    try:
        return FREQUENCY_ALIASES[key]
    except KeyError:
        known = sorted(FREQUENCY_PERIODS_PER_YEAR)
        raise ValueError(f"unknown frequency {token!r}; known frequencies: {known}") from None


def periods_per_year(token: str) -> float:
    return float(FREQUENCY_PERIODS_PER_YEAR[normalise_frequency(token)])


def parse_dataset_name(name: str) -> tuple:
    # granularity is the trailing "_"-token of "<poolkey>_<granularity>".
    stem = Path(name).stem
    pool_key, _, granularity = stem.rpartition("_")
    if not pool_key:
        raise ValueError(f"dataset name {name!r} does not follow '<poolkey>_<granularity>'")
    return pool_key, normalise_frequency(granularity)


def periods_per_year_from_dataset(name: str) -> float:
    _pool_key, frequency = parse_dataset_name(name)
    return float(FREQUENCY_PERIODS_PER_YEAR[frequency])


def periods_per_year_for_dataset(name: str) -> float:
    """Like :func:`periods_per_year_from_dataset`, but fall back to the hourly
    default when the name does not follow ``<poolkey>_<granularity>``."""
    try:
        return periods_per_year_from_dataset(name)
    except (ValueError, KeyError):
        return float(HOURLY_PERIODS_PER_YEAR)
