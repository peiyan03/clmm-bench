"""Data sources: the streams of MarketState the engine consumes.

``DataSource`` is the contract that decouples the simulation from where market
data comes from. The package includes a synthetic geometric-Brownian-motion
(GBM) source and a historical Parquet source for on-chain pool data.

The synthetic source uses only the standard library (``random``) for
reproducibility without external dependencies; heavier numerics (numpy) can be
introduced later behind this same interface.
"""

import math
import random
from abc import ABC, abstractmethod
from typing import Iterator, Optional

from .market import MarketState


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


class SyntheticGBMSource(DataSource):
    """Synthetic prices from a geometric Brownian motion (GBM).

    Generates a deterministic (seeded) price path with constant per-step volume
    and active liquidity -- useful for validating the engine against known
    behaviour before real data is wired in. The first state reports the initial
    price ``s0`` unchanged; each subsequent step applies one GBM increment.

    Parameters
    ----------
    s0:
        Initial price.
    mu, sigma:
        Per-step drift and volatility of log-returns.
    n_steps:
        Total number of states to generate (including the initial one).
    volume:
        Constant token1 volume reported each step (drives fee accrual).
    active_liquidity:
        Constant total active liquidity reported each step.
    seed:
        RNG seed for reproducibility.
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
        rng = random.Random(self.seed)
        price = self.s0
        # Drift term of the exact GBM solution for one unit step.
        drift = self.mu - 0.5 * self.sigma ** 2
        for t in range(self.n_steps):
            if t > 0:
                shock = rng.gauss(0.0, 1.0)
                price *= math.exp(drift + self.sigma * shock)
            yield MarketState(
                timestamp=float(t),
                price=price,
                volume=self.volume,
                active_liquidity=self.active_liquidity,
            )


class HistoricalParquetSource(DataSource):
    """Replay real Uniswap v3 pool data (from Parquet) as ``MarketState``s.

    The Parquet is produced by the Dune client (``clmm-fetch`` /
    ``clmm_bench.data_clients.dune_client.fetch``) and holds one row per time
    bar with columns::

        ts, swap_count, price_open, price_high, price_low, price_close,
        volume_usdc, volume_weth, liquidity_close

    Mapping to :class:`MarketState` (framework convention: token0 = ETH,
    token1 = USDC, ``price`` = USDC per ETH, numeraire = USDC):

    * ``price``            <- ``price_field`` (default ``price_close``)
    * ``volume``           <- ``volume_usdc``  (token1 units, drives fee accrual)
    * ``active_liquidity`` <- ``liquidity_close * liquidity_scale``

    The on-chain ``liquidity`` field is a raw integer that is *not* on the same
    scale as the framework's human-unit position liquidity ``L``. They are
    reconciled by ``liquidity_scale = 10 ** (-(dec0 + dec1) / 2)`` so simulated
    and existing liquidity are comparable. For a USDC(6)/
    WETH(18) pool that factor is ``1e-12`` (the default).

    Parameters
    ----------
    path:
        Path to the merged Parquet file.
    price_field:
        Which OHLC column to use as the step price (default ``price_close``).
    liquidity_scale:
        Raw-to-human liquidity conversion factor (default ``1e-12``).
    start, end:
        Optional ISO date/time strings (UTC) to restrict the replay window:
        ``start <= ts < end``.
    """

    def __init__(
        self,
        path: str,
        price_field: str = "price_close",
        liquidity_scale: float = 1e-12,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> None:
        self.path = path
        self.price_field = price_field
        if not math.isfinite(liquidity_scale) or liquidity_scale <= 0:
            raise ValueError("liquidity_scale must be positive and finite")
        self.liquidity_scale = liquidity_scale
        self.start = start
        self.end = end

    def _load(self):
        """Load, validate, sort, and optionally filter the Parquet data."""
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "HistoricalParquetSource needs pandas + pyarrow. "
                "Install with `pip install pandas pyarrow`."
            ) from exc

        df = pd.read_parquet(self.path)
        required = {"ts", "volume_usdc", "liquidity_close", self.price_field}
        missing = sorted(required.difference(df.columns))
        if missing:
            available = ", ".join(sorted(str(column) for column in df.columns))
            raise ValueError(
                "Historical Parquet is missing required columns: "
                f"{', '.join(missing)}. Available columns: {available or '<none>'}."
            )

        # Be robust to ts stored as strings (older ingestion runs).
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.sort_values("ts").reset_index(drop=True)
        if self.start is not None:
            df = df[df["ts"] >= pd.Timestamp(self.start, tz="UTC")]
        if self.end is not None:
            df = df[df["ts"] < pd.Timestamp(self.end, tz="UTC")]
        return df

    def stream(self) -> Iterator[MarketState]:
        """Yield validated historical bars as chronological market states."""
        df = self._load()
        for row in df.itertuples(index=False):
            ts = getattr(row, "ts")
            # Epoch seconds as a float -- stable for ordering and labelling.
            timestamp = ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
            liq = getattr(row, "liquidity_close")
            active_liquidity = (
                float(liq) * self.liquidity_scale if liq is not None else None
            )
            yield MarketState(
                timestamp=timestamp,
                price=float(getattr(row, self.price_field)),
                volume=float(getattr(row, "volume_usdc")),
                active_liquidity=active_liquidity,
            )
