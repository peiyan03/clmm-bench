"""CLMM-Bench: a benchmarking framework for Uniswap v3 LP strategies.

This package is a compact research prototype: an end-to-end pipeline from
synthetic or historical data through strategy execution, v3 position math, and
performance metrics.

The two extension points are abstract base classes:

* :class:`DataSource`  -- where market data comes from (synthetic, on-chain...).
* :class:`Strategy`    -- where/when liquidity is placed (passive, reset...).

Everything else (position math, fee accrual, metrics) is plain functions and
small data objects.
"""
from .market import MarketState
from .pool import Pool
from .position import LPPosition
from .data import DataSource, SyntheticGBMSource, HistoricalParquetSource
from .strategy import Strategy, PassiveStrategy, ResetStrategy
from .engine import SimulationEngine, StepRecord, accrue_fee
from . import v3_math, metrics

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
