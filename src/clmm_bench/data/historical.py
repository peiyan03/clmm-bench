"""Historical data sources: replay real Uniswap v3 pool data from Parquet.

The Parquet files are produced by the ingestion clients under
:mod:`clmm_bench.data.clients`; this module only *replays* them through the
:class:`~clmm_bench.data.base.DataSource` interface. ``pandas`` is imported
lazily so the core framework stays stdlib-only until real data is replayed.
"""

import math
from typing import Iterator, Optional

from ..core.market import MarketState
from .base import DataSource


class HistoricalParquetSource(DataSource):
    """Replay real Uniswap v3 pool data (from Parquet) as ``MarketState``s.

    The Parquet is produced by the Dune client (``clmm-fetch`` /
    ``clmm_bench.data.clients.dune.fetch``) and holds one row per time bar with
    columns::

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
