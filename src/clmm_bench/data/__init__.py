"""Data layer: market-data sources, pool metadata, and ingestion clients.

:class:`DataSource` is the contract the engine consumes;
:class:`SyntheticGBMSource` is a simple synthetic source for testing and demos;
:class:`HistoricalParquetSource` is a source that reads historical data from Parquet files.

The :mod:`clmm_bench.data.pools` module holds shared pool metadata, while
:mod:`clmm_bench.data.clients` holds provider-specific fetchers that produce
historical Parquet files.
"""

from .base import DataSource
from .historical import HistoricalParquetSource
from .synthetic import SyntheticGBMSource
from .pools import PoolSpec, register_pool, get_pool

__all__ = ["DataSource", "SyntheticGBMSource", "HistoricalParquetSource", 
           "PoolSpec", "register_pool", "get_pool"]
