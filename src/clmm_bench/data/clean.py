"""Clean isolated price outliers from merged Parquet bars.

The raw monthly fetches stay untouched. This module writes derived analysis
files under ``data/clean`` by dropping bars whose close price falls outside the
pool's wide ``price_sanity`` band. The engine currently consumes close prices,
so this is the least-invasive analysis cleaning rule.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .pools import POOL_REGISTRY, get_pool

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"
PRICE_COLUMNS = ("price_open", "price_high", "price_low", "price_close")
DEFAULT_OUTLIER_COLUMNS = ("price_close",)


@dataclass(frozen=True)
class CleanResult:
    """Summary of one cleaned pool file."""

    pool_key: str
    source_path: Path
    output_path: Path
    input_rows: int
    output_rows: int
    dropped_timestamps: tuple[str, ...]
    price_min_before: float
    price_max_before: float
    price_min_after: float
    price_max_after: float

    @property
    def dropped_rows(self) -> int:
        return self.input_rows - self.output_rows


def default_input_path(pool_key: str, granularity: str = "hour") -> Path:
    """Return the canonical merged raw file path."""
    return DATA_DIR / f"{pool_key}_{granularity}.parquet"


def default_output_path(pool_key: str, granularity: str = "hour") -> Path:
    """Return the canonical cleaned analysis file path."""
    return CLEAN_DIR / f"{pool_key}_{granularity}.parquet"


def clean_price_outliers(df, pool, price_columns: Sequence[str] = DEFAULT_OUTLIER_COLUMNS):
    """Drop rows whose selected price columns fall outside ``pool.price_sanity``."""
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

    low, high = band
    invalid = (
        frame[list(price_columns)]
        .apply(lambda column: (column < low) | (column > high))
        .any(axis=1)
    )
    clean = frame.loc[~invalid].reset_index(drop=True)
    if clean.empty:
        raise ValueError("cleaning would drop every row")
    dropped = tuple(frame.loc[invalid, "ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    return clean, dropped


def clean_pool(
    pool_key: str,
    granularity: str = "hour",
    input_dir: Path = DATA_DIR,
    output_dir: Path = CLEAN_DIR,
    price_columns: Sequence[str] = DEFAULT_OUTLIER_COLUMNS,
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
    clean, dropped = clean_price_outliers(df, pool, price_columns=price_columns)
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
        dropped_timestamps=dropped,
        price_min_before=before_min,
        price_max_before=before_max,
        price_min_after=after_min,
        price_max_after=after_max,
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

    for key in keys:
        columns = PRICE_COLUMNS if args.ohlc else DEFAULT_OUTLIER_COLUMNS
        result = clean_pool(key, args.granularity, args.input_dir, args.output_dir, columns)
        print(f"\n--- {key} ---")
        print(f"source : {result.source_path}")
        print(f"output : {result.output_path}")
        print(f"rows   : {result.input_rows:,} -> {result.output_rows:,} "
              f"(dropped {result.dropped_rows:,})")
        print(f"price  : {result.price_min_before:,.6g} .. {result.price_max_before:,.6g} "
              f"-> {result.price_min_after:,.6g} .. {result.price_max_after:,.6g}")
        if result.dropped_timestamps:
            print("dropped timestamps:")
            for timestamp in result.dropped_timestamps:
                print(f"  - {timestamp}")
        else:
            print("no outliers dropped")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
