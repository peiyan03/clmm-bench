"""The ``DataSource`` abstraction: the stream of ``MarketState`` the engine consumes.

``DataSource`` is the contract that decouples the simulation from where market
data comes from. Concrete sources live in sibling modules
(:mod:`clmm_bench.data.synthetic`, :mod:`clmm_bench.data.historical`); the
ingestion clients that *produce* the historical files live under
:mod:`clmm_bench.data.clients`.
"""

from abc import ABC, abstractmethod
from typing import Iterator

from ..core.market import MarketState


class DataSource(ABC):
    """Abstract base class for market-data providers.

    A data source yields an ordered sequence of :class:`MarketState` snapshots.
    Implementations may read from files, on-chain queries, or generate data
    synthetically.
    """

    @abstractmethod
    def stream(self) -> Iterator[MarketState]:
        """Yield :class:`MarketState` snapshots in chronological order."""

    def __iter__(self) -> Iterator[MarketState]:
        # Convenience so callers can write ``for state in source``.
        return self.stream()
