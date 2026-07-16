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
        volume_numeraire, volume_base, liquidity_close

    Mapping to :class:`MarketState` (framework convention: ``token0`` is the
    *base* asset, ``token1`` the *numeraire*, and ``price`` = numeraire per
    base -- e.g. USDC per ETH for the USDC/WETH pools, WETH per wstETH for
    wstETH/WETH):

    * ``price``            <- ``price_field`` (default ``price_close``)
    * ``volume``           <- ``volume_numeraire`` (token1 units, drives fee accrual)
    * ``active_liquidity`` <- ``liquidity_close * liquidity_scale``

    .. note::
       Parquet written before the multi-pool generalisation names the volume
       columns ``volume_usdc`` / ``volume_weth`` (they hardcoded the USDC/WETH
       pool). ``volume_usdc`` is accepted as a synonym of ``volume_numeraire``
       so those files still replay unchanged -- the two are identical for that
       pool (verified against Dune queries 7655686 and 7981577).

    The on-chain ``liquidity`` field is a raw integer that is *not* on the same
    scale as the framework's human-unit position liquidity ``L``. They are
    reconciled by ``liquidity_scale = 10 ** (-(dec0 + dec1) / 2)`` so simulated
    and existing liquidity are comparable. For a USDC(6)/
    WETH(18) pool that factor is ``1e-12`` (the default); pass the value from
    the pool's :attr:`~clmm_bench.data.pools.UniswapV3PoolSpec.liquidity_scale`
    for any other pool.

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
    reindex:
        Optional calendar cadence. ``"hour"`` inserts quiet hourly bars, forward
        filling price/liquidity and setting missing-hour volume to zero.
    """

    def __init__(
        self,
        path: str,
        price_field: str = "price_close",
        liquidity_scale: float = 1e-12,
        start: Optional[str] = None,
        end: Optional[str] = None,
        reindex: Optional[str] = None,
    ) -> None:
        self.path = path
        self.price_field = price_field
        if not math.isfinite(liquidity_scale) or liquidity_scale <= 0:
            raise ValueError("liquidity_scale must be positive and finite")
        self.liquidity_scale = liquidity_scale
        self.start = start
        self.end = end
        if reindex not in (None, "hour"):
            raise ValueError("reindex must be None or 'hour'")
        self.reindex = reindex
        self._volume_field: Optional[str] = None

    #: Volume column names, in priority order. ``volume_usdc`` is the legacy
    #: USDC/WETH-only name kept for backward compatibility (see class docstring).
    VOLUME_FIELDS = ("volume_numeraire", "volume_usdc")

    def _resolve_volume_field(self, columns) -> Optional[str]:
        """Return the first present volume column, or ``None`` if there is none."""
        return next((name for name in self.VOLUME_FIELDS if name in columns), None)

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
        # Report every schema problem in one error, not just the first one.
        missing = sorted({"ts", "liquidity_close", self.price_field}.difference(df.columns))
        self._volume_field = self._resolve_volume_field(df.columns)
        if self._volume_field is None:
            missing.append(" or ".join(self.VOLUME_FIELDS))
        if missing:
            available = ", ".join(sorted(str(column) for column in df.columns))
            raise ValueError(
                "Historical Parquet is missing required columns: "
                f"{', '.join(missing)}. Available columns: {available or '<none>'}."
            )

        # Be robust to ts stored as strings (older ingestion runs).
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        df = df.sort_values("ts").reset_index(drop=True)
        if self.reindex == "hour":
            df = self._reindex_hourly(df)
        if self.start is not None:
            df = df[df["ts"] >= pd.Timestamp(self.start, tz="UTC")]
        if self.end is not None:
            df = df[df["ts"] < pd.Timestamp(self.end, tz="UTC")]
        return df

    def _reindex_hourly(self, df):
        """Insert zero-volume quiet hours for a uniform decision cadence."""
        if df.empty:
            return df
        volume_field = self._volume_field
        assert volume_field is not None
        start = df["ts"].min().floor("h")
        end = df["ts"].max().floor("h")
        # Build the index via pandas after import in _load; avoids a module-level
        # dependency while keeping the reindex policy close to the source.
        import pandas as pd

        hourly_index = pd.date_range(start, end, freq="h", tz="UTC")
        hourly = df.set_index("ts").reindex(hourly_index)
        fill_columns = [self.price_field, "liquidity_close"]
        hourly[fill_columns] = hourly[fill_columns].ffill()
        hourly[volume_field] = hourly[volume_field].fillna(0.0)
        hourly = hourly.dropna(subset=[self.price_field, "liquidity_close"])
        hourly = hourly.reset_index().rename(columns={"index": "ts"})
        return hourly

    @staticmethod
    def _optional(value) -> Optional[float]:
        """Return ``float(value)`` or ``None`` for missing/NaN cells (quiet hours)."""
        if value is None:
            return None
        value = float(value)
        return None if math.isnan(value) else value

    def stream(self) -> Iterator[MarketState]:
        """Yield validated historical bars as chronological market states."""
        df = self._load()
        volume_field = self._volume_field
        assert volume_field is not None  # _load() raises if no volume column
        has_high = "price_high" in df.columns
        has_low = "price_low" in df.columns
        for row in df.itertuples(index=False):
            ts = getattr(row, "ts")
            # Epoch seconds as a float -- stable for ordering and labelling.
            timestamp = ts.timestamp() if hasattr(ts, "timestamp") else float(ts)
            liq = getattr(row, "liquidity_close")
            active_liquidity = (
                float(liq) * self.liquidity_scale if liq is not None else None
            )
            # High/low drive intra-bar fee eligibility; absent (legacy files) or
            # NaN (reindexed quiet hours) -> None -> close-only fallback.
            high = self._optional(getattr(row, "price_high")) if has_high else None
            low = self._optional(getattr(row, "price_low")) if has_low else None
            yield MarketState(
                timestamp=timestamp,
                price=float(getattr(row, self.price_field)),
                volume=float(getattr(row, volume_field)),
                active_liquidity=active_liquidity,
                high=high,
                low=low,
            )
