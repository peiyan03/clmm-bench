"""CLMM-Bench: a benchmarking framework for Uniswap v3 LP strategies.

An end-to-end pipeline from synthetic or historical data through strategy
execution, v3 position math, and performance metrics. The package is organised
along that pipeline:

* :mod:`clmm_bench.core`        -- domain objects (MarketState, Pool, LPPosition) + v3 math
* :mod:`clmm_bench.data`        -- data sources + ingestion clients
* :mod:`clmm_bench.strategies`  -- the LP strategy taxonomy
* :mod:`clmm_bench.engine`      -- the event-driven simulation engine + fee model
* :mod:`clmm_bench.metrics`     -- performance metrics
* :mod:`clmm_bench.evaluation`, :mod:`clmm_bench.reporting` -- reserved homes for
  cross-strategy evaluation and result reporting.

The two extension points are abstract base classes:

* :class:`DataSource`  -- where market data comes from (synthetic, on-chain...).
* :class:`Strategy`    -- where/when liquidity is placed (passive, reset...).

The names below are re-exported here so the public API stays stable regardless of
the internal module layout.
"""

from .core import LPPosition, MarketState, Pool, v3_math
from .data import DataSource, HistoricalParquetSource, SyntheticGBMSource
from .strategies import PassiveStrategy, ResetStrategy, Strategy
from .engine import SimulationEngine, StepRecord, accrue_fee
from . import metrics

__all__ = [
    "MarketState",
    "Pool",
    "LPPosition",
    "DataSource",
    "SyntheticGBMSource",
    "HistoricalParquetSource",
    "Strategy",
    "PassiveStrategy",
    "ResetStrategy",
    "SimulationEngine",
    "StepRecord",
    "accrue_fee",
    "v3_math",
    "metrics",
]
