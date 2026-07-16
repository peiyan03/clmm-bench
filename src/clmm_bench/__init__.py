"""CLMM-Bench: a benchmarking framework for Uniswap v3 LP strategies.

An end-to-end pipeline from synthetic or historical data through strategy
execution, v3 position math, and performance metrics. The package is organised in
three stages -- **data** (input) -> **system** (simulate) -> **analysis** (measure)
-- over a shared **core** kernel:

* :mod:`clmm_bench.core`      -- shared domain objects (MarketState, Pool, LPPosition) + v3 math
* :mod:`clmm_bench.data`      -- data sources + ingestion clients (the input)
* :mod:`clmm_bench.system`    -- the simulation: ``engine`` (event-driven backtester + fee model) and ``strategies`` (the LP taxonomy)
* :mod:`clmm_bench.analysis`  -- the measurement: ``metrics``, ``evaluation`` (selection / walk-forward / overfitting diagnostics), and ``reporting``

The two extension points are abstract base classes:

* :class:`DataSource`  -- where market data comes from (synthetic, on-chain...).
* :class:`Strategy`    -- where/when liquidity is placed (passive, reset...).
"""

from .core import LPPosition, MarketState, Pool, v3_math
from .data import DataSource, HistoricalParquetSource, SyntheticGBMSource
from .system.strategies import PassiveStrategy, ResetStrategy, Strategy
from .system.engine import SimulationEngine, StepRecord, accrue_fee
from .analysis import metrics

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
