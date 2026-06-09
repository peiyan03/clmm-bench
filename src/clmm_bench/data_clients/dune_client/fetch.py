"""Fetch historical Uniswap v3 pool bars from Dune into local Parquet.

This is the *offline ingestion* half of the CLMM-Bench data pipeline. It runs a
saved, parameterised Dune query (hourly/daily OHLCV + active liquidity) month by
month, caches each month to Parquet, then merges them into a single file the
backtest reads via :class:`clmm_bench.data.HistoricalParquetSource`.

Pools come from the registry in :mod:`clmm_bench.data_clients.pools`; pick one
with ``--pool`` and add new ones there.

Why month-by-month
------------------
* keeps each Dune execution small and cheap;
* makes the pull *resumable* -- already-downloaded months are skipped;
* bounds memory and lets a long pull be interrupted and continued.

Cache once, backtest many times: after this runs, simulations read the local
Parquet with no API calls and no Dune credits.

Usage
-----
    export DUNE_API_KEY=...            # dune.com -> Settings -> API
    pip install -e ".[dune]"          # dune-client, pandas, pyarrow

    # default: USDC/WETH 0.05%, hourly, last 3 years
    clmm-fetch
    # equivalently: python -m clmm_bench.data_clients.dune_client.fetch

    # explicit window / granularity
    clmm-fetch --start 2023-06-01 --end 2026-06-01 --granularity hour

    # re-download a window even if cached
    clmm-fetch --start 2026-05-01 --end 2026-06-01 --force

Output
------
    data/raw/<pool>/<YYYY-MM>_<gran>.parquet   per-month cache (resumable)
    data/<pool>_<granularity>.parquet          merged file for the backtest
"""

import argparse
import os
import sys
from datetime import date
from pathlib import Path

from ..pools import POOL_REGISTRY, get_pool

# Saved Dune query: "CLMM-Bench: USDC/WETH 0.05% hourly OHLCV+liquidity".
# Params: pool_address (text), start_date (text), end_date (text), granularity (text).
DEFAULT_QUERY_ID = 7655686

# Repository root, four levels up from this file:
#   <root>/src/clmm_bench/data_clients/dune_client/fetch.py
ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = ROOT / "data"


def iter_months(start: date, end: date):
    """Yield ``(month_key, chunk_start, chunk_end)`` covering ``[start, end)``.

    ``month_key`` is the first day of each calendar month (used for the cache
    filename); the chunk bounds are clipped to the requested ``[start, end)``.
    """
    cur = date(start.year, start.month, 1)
    while cur < end:
        nxt = date(cur.year + 1, 1, 1) if cur.month == 12 else date(cur.year, cur.month + 1, 1)
        yield cur, max(cur, start), min(nxt, end)
        cur = nxt


def fetch_chunk(client, query_id, address, chunk_start, chunk_end, granularity, performance):
    """Run the Dune query for one [chunk_start, chunk_end) window -> DataFrame."""
    from dune_client.query import QueryBase
    from dune_client.types import QueryParameter

    query = QueryBase(
        query_id=query_id,
        params=[
            QueryParameter.text_type("pool_address", address),
            QueryParameter.text_type("start_date", chunk_start.isoformat()),
            QueryParameter.text_type("end_date", chunk_end.isoformat()),
            QueryParameter.text_type("granularity", granularity),
        ],
    )
    # Decoded community datasets (e.g. uniswap_v3_ethereum) ONLY run on Dune's
    # free engine; requesting medium/large returns HTTP 400. dune-client defaults
    # to "medium", so we pass the tier explicitly (default "free", no credits).
    df = client.run_query_dataframe(query, performance=performance)
    # dune-client returns the CSV path -> ts arrives as strings; store it as a
    # proper UTC timestamp so the Parquet has a datetime column.
    if "ts" in df.columns:
        import pandas as pd
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df


def parse_args(argv=None):
    today = date.today()
    try:
        default_start = today.replace(year=today.year - 3)
    except ValueError:  # 29 Feb in a non-leap target year
        default_start = today.replace(year=today.year - 3, day=28)

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool", default="usdc_weth_005", choices=sorted(POOL_REGISTRY),
                   help="pool key from the registry (default: usdc_weth_005)")
    p.add_argument("--start", default=default_start.isoformat(),
                   help="inclusive start date YYYY-MM-DD (default: 3 years ago)")
    p.add_argument("--end", default=today.isoformat(),
                   help="exclusive end date YYYY-MM-DD (default: today)")
    p.add_argument("--granularity", default="hour", choices=["hour", "day"],
                   help="bar size (default: hour)")
    p.add_argument("--query-id", type=int, default=DEFAULT_QUERY_ID,
                   help="Dune query id to execute (default: %(default)s)")
    p.add_argument("--performance", default="free",
                   help="Dune engine tier (default: free). Decoded tables like "
                        "uniswap_v3_ethereum ONLY support 'free'; medium/large 400.")
    p.add_argument("--force", action="store_true",
                   help="re-download months even if their cache file exists")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    api_key = os.environ.get("DUNE_API_KEY")
    if not api_key:
        sys.exit("ERROR: set DUNE_API_KEY (dune.com -> Settings -> API).")

    try:
        from dune_client.client import DuneClient
    except ImportError:
        sys.exit('ERROR: missing deps. Run: pip install -e ".[dune]"')
    import pandas as pd

    pool = get_pool(args.pool)
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    if start >= end:
        sys.exit(f"ERROR: --start ({start}) must be before --end ({end}).")

    raw_dir = DATA_DIR / "raw" / args.pool
    raw_dir.mkdir(parents=True, exist_ok=True)
    client = DuneClient(api_key)

    print(f"Fetching {pool.label} [{args.pool}] {args.granularity} bars "
          f"{start} -> {end}\n  query_id={args.query_id}  address={pool.address}")

    chunk_paths = []
    for month_key, cs, ce in iter_months(start, end):
        out = raw_dir / f"{month_key:%Y-%m}_{args.granularity}.parquet"
        chunk_paths.append(out)
        if out.exists() and not args.force:
            print(f"  skip  {month_key:%Y-%m}  (cached)")
            continue
        print(f"  fetch {month_key:%Y-%m}  ({cs} -> {ce}) ...", end="", flush=True)
        df = fetch_chunk(client, args.query_id, pool.address, cs, ce,
                         args.granularity, args.performance)
        df.to_parquet(out, engine="pyarrow", compression="zstd")
        print(f" {len(df):>5} rows")

    # ---- merge all cached months into one file for the backtest ----------
    frames = [pd.read_parquet(p) for p in chunk_paths if p.exists()]
    if not frames:
        sys.exit("ERROR: no data fetched.")
    merged = pd.concat(frames, ignore_index=True)
    # Coerce ts to UTC datetime (older caches may hold it as strings).
    merged["ts"] = pd.to_datetime(merged["ts"], utc=True)
    merged = (merged.drop_duplicates(subset="ts", keep="last")
                    .sort_values("ts")
                    .reset_index(drop=True))

    merged_path = DATA_DIR / f"{args.pool}_{args.granularity}.parquet"
    merged.to_parquet(merged_path, engine="pyarrow", compression="zstd")

    size_mb = merged_path.stat().st_size / 1e6
    print(f"\nMerged {len(merged):,} bars -> {merged_path}  ({size_mb:.1f} MB)")
    print(f"  range : {merged['ts'].min()}  ->  {merged['ts'].max()}")
    print(f"  price : {merged['price_close'].min():.0f} .. {merged['price_close'].max():.0f} USDC/ETH")
    print(f"\nBacktest with:\n"
          f"  from clmm_bench import HistoricalParquetSource\n"
          f"  src = HistoricalParquetSource('{merged_path.relative_to(ROOT)}', "
          f"liquidity_scale={pool.liquidity_scale})")


if __name__ == "__main__":
    main()
