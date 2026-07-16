"""Clean isolated price outliers from merged Parquet bars.

The raw monthly fetches stay untouched. This module writes derived analysis
files under ``data/clean`` by dropping bad ``price_close`` bars. The engine
consumes close prices, so this is the least-invasive analysis cleaning rule.

Two independent rules, both dropping the whole bar:

1. **Sanity band** -- a wide ``price_sanity`` guard against order-of-magnitude
   (decimals) errors, e.g. a 1.27e9 print.
2. **Spike filter** -- an in-band *thin-liquidity spike* guard: a close that
   deviates far from its local (centred rolling-median) neighbourhood **in a
   low-swap hour** is a single-swap dislocation, not a market move. 
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from clmm_bench.data._paths import DATA_DIR

from .pools import POOL_REGISTRY, get_pool

CLEAN_DIR = DATA_DIR / "clean"
PRICE_COLUMNS = ("price_open", "price_high", "price_low", "price_close")
DEFAULT_OUTLIER_COLUMNS = ("price_close",)

# Spike filter (rule 2). A bar is a thin-liquidity spike when its close deviates
# more than SPIKE_THRESHOLD from a centred SPIKE_WINDOW-hour rolling median AND
# the hour has fewer than SPIKE_MAX_SWAPS swaps. The swap gate keeps a genuine
# fast move (which happens in a busy hour) from being clipped.
SPIKE_WINDOW = 24
SPIKE_THRESHOLD = 0.30
SPIKE_MAX_SWAPS = 60
SPIKE_MIN_PERIODS = 6


@dataclass(frozen=True)
class CleanResult:
    """Summary of one cleaned pool file."""

    pool_key: str
    source_path: Path
    output_path: Path
    input_rows: int
    output_rows: int
    dropped_timestamps: tuple[str, ...]      # dropped by the sanity band (rule 1)
    price_min_before: float
    price_max_before: float
    price_min_after: float
    price_max_after: float
    spike_timestamps: tuple[str, ...] = ()   # dropped by the spike filter (rule 2)

    @property
    def dropped_rows(self) -> int:
        return self.input_rows - self.output_rows


def flag_price_spikes(
    frame,
    threshold: float = SPIKE_THRESHOLD,
    window: int = SPIKE_WINDOW,
    max_swaps: int = SPIKE_MAX_SWAPS,
):
    """Boolean mask of thin-liquidity ``price_close`` spikes.

    A bar is a spike when its close deviates more than ``threshold`` from a
    centred ``window``-hour rolling median **and** -- when a ``swap_count``
    column is present -- the hour has fewer than ``max_swaps`` swaps. The rolling
    median is robust to the isolated spikes themselves; the swap gate protects a
    genuine fast move (which occurs in a busy hour) from being flagged.
    """
    import pandas as pd

    close = frame["price_close"]
    median = close.rolling(window, center=True, min_periods=SPIKE_MIN_PERIODS).median()
    deviation = (close - median).abs() / median
    is_spike = deviation > threshold
    if "swap_count" in frame.columns:
        is_spike = is_spike & (frame["swap_count"] < max_swaps)
    return is_spike.fillna(False)


def default_input_path(pool_key: str, granularity: str = "hour") -> Path:
    """Return the canonical merged raw file path."""
    return DATA_DIR / f"{pool_key}_{granularity}.parquet"


def default_output_path(pool_key: str, granularity: str = "hour") -> Path:
    """Return the canonical cleaned analysis file path."""
    return CLEAN_DIR / f"{pool_key}_{granularity}.parquet"


def clean_price_outliers(
    df,
    pool,
    price_columns: Sequence[str] = DEFAULT_OUTLIER_COLUMNS,
    spike_threshold: Optional[float] = SPIKE_THRESHOLD,
):
    """Drop out-of-band price bars, then in-band thin-liquidity spikes.

    Returns ``(clean, band_dropped, spike_dropped)``: the cleaned frame and the
    timestamps removed by each rule. The band rule (``price_sanity``) runs first;
    the spike rule then runs on the band-clean survivors, so the two drop-sets are
    disjoint. Pass ``spike_threshold=None`` to disable the spike rule (band only).
    """
    import pandas as pd

    band = getattr(pool, "price_sanity", None)
    if band is None:
        raise ValueError(f"pool {pool.key!r} has no price_sanity band")
    missing = [column for column in ("ts", *price_columns) if column not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")

    frame = df.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    frame = (
        frame.drop_duplicates(subset="ts", keep="last")
        .sort_values("ts")
        .reset_index(drop=True)
    )

    def _stamps(sub) -> tuple:
        return tuple(sub["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))

    # Rule 1 -- sanity band (decimals guard).
    low, high = band
    out_of_band = (
        frame[list(price_columns)]
        .apply(lambda column: (column < low) | (column > high))
        .any(axis=1)
    )
    band_dropped = _stamps(frame.loc[out_of_band])
    banded = frame.loc[~out_of_band].reset_index(drop=True)

    # Rule 2 -- thin-liquidity spike filter, on the band-clean survivors.
    if spike_threshold is None:
        spikes = pd.Series(False, index=banded.index)
    else:
        spikes = flag_price_spikes(banded, threshold=spike_threshold)
    spike_dropped = _stamps(banded.loc[spikes])
    clean = banded.loc[~spikes].reset_index(drop=True)

    if clean.empty:
        raise ValueError("cleaning would drop every row")
    return clean, band_dropped, spike_dropped


def clean_pool(
    pool_key: str,
    granularity: str = "hour",
    input_dir: Path = DATA_DIR,
    output_dir: Path = CLEAN_DIR,
    price_columns: Sequence[str] = DEFAULT_OUTLIER_COLUMNS,
    spike_threshold: Optional[float] = SPIKE_THRESHOLD,
) -> CleanResult:
    """Clean one merged pool file and write it to ``output_dir``."""
    import pandas as pd

    pool = get_pool(pool_key)
    source_path = Path(input_dir) / f"{pool_key}_{granularity}.parquet"
    output_path = Path(output_dir) / f"{pool_key}_{granularity}.parquet"
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    df = pd.read_parquet(source_path)
    before_min = float(df["price_close"].min())
    before_max = float(df["price_close"].max())
    clean, band_dropped, spike_dropped = clean_price_outliers(
        df, pool, price_columns=price_columns, spike_threshold=spike_threshold
    )
    after_min = float(clean["price_close"].min())
    after_max = float(clean["price_close"].max())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(output_path, engine="pyarrow", compression="zstd")
    return CleanResult(
        pool_key=pool_key,
        source_path=source_path,
        output_path=output_path,
        input_rows=len(df),
        output_rows=len(clean),
        dropped_timestamps=band_dropped,
        price_min_before=before_min,
        price_max_before=before_max,
        price_min_after=after_min,
        price_max_after=after_max,
        spike_timestamps=spike_dropped,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY),
                        help="pool key to clean; repeatable. Default: every fetched pool.")
    parser.add_argument("--granularity", default="hour", choices=["hour", "day"])
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=CLEAN_DIR)
    parser.add_argument("--ohlc", action="store_true",
                        help="strict mode: drop rows if any OHLC price is outside sanity band "
                             "(default checks price_close only, matching the engine input)")
    parser.add_argument("--spike-threshold", type=float, default=SPIKE_THRESHOLD, metavar="FRAC",
                        help="thin-liquidity spike filter: drop a low-swap bar whose close "
                             "deviates more than FRAC from its 24h rolling median "
                             "(default: %(default)s)")
    parser.add_argument("--no-spike-filter", action="store_true",
                        help="disable the spike filter (sanity band only)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    keys = args.pool or [
        key for key in sorted(POOL_REGISTRY)
        if (args.input_dir / f"{key}_{args.granularity}.parquet").exists()
    ]
    if not keys:
        parser.error(f"no merged Parquet files found in {args.input_dir}")

    spike_threshold = None if args.no_spike_filter else args.spike_threshold
    for key in keys:
        columns = PRICE_COLUMNS if args.ohlc else DEFAULT_OUTLIER_COLUMNS
        result = clean_pool(key, args.granularity, args.input_dir, args.output_dir,
                            columns, spike_threshold)
        print(f"\n--- {key} ---")
        print(f"source : {result.source_path}")
        print(f"output : {result.output_path}")
        print(f"rows   : {result.input_rows:,} -> {result.output_rows:,} "
              f"(dropped {result.dropped_rows:,}: {len(result.dropped_timestamps)} band, "
              f"{len(result.spike_timestamps)} spike)")
        print(f"price  : {result.price_min_before:,.6g} .. {result.price_max_before:,.6g} "
              f"-> {result.price_min_after:,.6g} .. {result.price_max_after:,.6g}")
        if result.dropped_timestamps:
            print("out-of-band timestamps:")
            for timestamp in result.dropped_timestamps:
                print(f"  - {timestamp}")
        if result.spike_timestamps:
            print("thin-liquidity spike timestamps:")
            for timestamp in result.spike_timestamps:
                print(f"  - {timestamp}")
        if not result.dropped_timestamps and not result.spike_timestamps:
            print("no outliers dropped")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
