"""Data-client layer: pool specifications and provider-specific fetchers.

This subpackage holds the *ingestion* side of CLMM-Bench -- the on-chain pool
registry (:mod:`clmm_bench.data_clients.pools`) and provider-specific clients
that pull raw data into local Parquet. Today the only provider is Dune
(:mod:`clmm_bench.data_clients.dune_client`); adding another (e.g. an RPC or
subgraph client) means adding a sibling subpackage that targets the same pools.

The pool registry is pure standard library and safe to import anywhere. The
provider clients import their heavy dependencies (``dune-client``, ``pandas``)
lazily, so importing this package never requires the optional data extras.
"""
from .pools import (
    POOL_REGISTRY,
    PoolSpec,
    UniswapV3PoolSpec,
    get_pool,
    register_pool,
)

__all__ = [
    "PoolSpec",
    "UniswapV3PoolSpec",
    "POOL_REGISTRY",
    "register_pool",
    "get_pool",
]
