"""Synthetic data source: random prices for trying the pipeline without real data.

This project runs on real Uniswap v3 pool data (see
:class:`~clmm_bench.data.historical.HistoricalParquetSource`). This module is a
lightweight fallback: a simple, seeded geometric Brownian motion (GBM) price
path so the whole engine can be exercised end-to-end on random data -- for
demos, smoke-tests, or a quick sanity check -- without fetching anything
on-chain. It is deliberately minimal and is *not* meant to model specific
market regimes.

Standard library only (``random``), so importing the core stays dependency-free.
"""

import math
import random
from typing import Iterator

from ..core.market import MarketState
from .base import DataSource


class SyntheticGBMSource(DataSource):
    """A simple, seeded geometric Brownian motion (GBM) price source.

    Produces a deterministic random price path through the standard
    :class:`~clmm_bench.data.base.DataSource` interface, reporting a constant
    volume and active liquidity on every bar. The first bar reports ``s0``
    unchanged; each later bar multiplies the price by

        exp((mu - 0.5 * sigma ** 2) + sigma * Z),   Z ~ Normal(0, 1),

    the exact one-step GBM update. The same ``seed`` always yields the same
    path, so runs are reproducible.

    This is a convenience for running the framework on random data, not a
    calibrated market model.

    Parameters
    ----------
    s0:
        Initial price (token0 priced in token1 units); must be positive.
    mu, sigma:
        Per-step drift and volatility of the log-returns (``sigma >= 0``).
    n_steps:
        Number of bars to generate, including the initial one.
    volume:
        Constant token1 volume reported on every bar (drives fee accrual).
    active_liquidity:
        Constant total active liquidity reported on every bar.
    seed:
        Random number generator seed, for reproducibility.
    """

    def __init__(
        self,
        s0: float = 2000.0,
        mu: float = 0.0,
        sigma: float = 0.02,
        n_steps: int = 500,
        volume: float = 1_000_000.0,
        active_liquidity: float = 5_000_000.0,
        seed: int = 0,
    ) -> None:
        if s0 <= 0:
            raise ValueError("s0 must be positive")
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        if n_steps < 0:
            raise ValueError("n_steps must be non-negative")
        if volume < 0:
            raise ValueError("volume must be non-negative")
        if active_liquidity < 0:
            raise ValueError("active_liquidity must be non-negative")

        self.s0 = s0
        self.mu = mu
        self.sigma = sigma
        self.n_steps = n_steps
        self.volume = volume
        self.active_liquidity = active_liquidity
        self.seed = seed

    def stream(self) -> Iterator[MarketState]:
        """Yield ``n_steps`` market states along one seeded GBM price path."""
        rng = random.Random(self.seed)
        price = self.s0
        drift = self.mu - 0.5 * self.sigma ** 2  # exact one-step GBM drift
        for t in range(self.n_steps):
            if t > 0:
                price *= math.exp(drift + self.sigma * rng.gauss(0.0, 1.0))
            yield MarketState(
                timestamp=float(t),
                price=price,
                volume=self.volume,
                active_liquidity=self.active_liquidity,
            )
