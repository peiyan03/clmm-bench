"""Data layer: market-data sources (:class:`DataSource` and its synthetic and
historical-Parquet implementations), pool metadata, and ingestion clients."""

from .base import DataSource
from .historical import HistoricalParquetSource
from .synthetic import SyntheticGBMSource
from .pools import PoolSpec, register_pool, get_pool

__all__ = ["DataSource", "SyntheticGBMSource", "HistoricalParquetSource", 
           "PoolSpec", "register_pool", "get_pool"]
