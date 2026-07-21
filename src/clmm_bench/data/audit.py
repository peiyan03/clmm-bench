"""Integrity audit of fetched Parquet bars (``clmm-check data``).

Run this **before trusting a freshly fetched dataset**. Ingestion can go wrong in
ways that produce perfectly plausible-looking numbers -- the failure mode that
matters most here is a wrong ``decimals0``/``decimals1`` or ``invert_price``,
which yields prices off by many orders of magnitude and *no error anywhere*. The
:attr:`~clmm_bench.data.pools.PoolSpec.price_sanity` band exists to catch exactly
that, mechanically, instead of relying on someone remembering what wstETH ought
to cost.

What it checks, per pool
------------------------
* **Schema** -- required columns present.
* **Timestamps** -- unique, strictly increasing, timezone-aware UTC.
* **Coverage** -- bars present vs. whole hours spanned; gap count and worst gap.
* **Price** -- finite, strictly positive, inside the pool's sanity band, and
  OHLC-consistent (``low <= open, close <= high``).
* **Thin-liquidity spikes** -- in-band closes that jump far from their local
  neighbourhood in a low-swap hour (a `WARN`; the sanity band cannot catch these,
  and ``clean.py`` removes them).
* **Volume** -- finite and non-negative.
* **Liquidity** -- finite and positive; reports the scaled ``active_liquidity``
  magnitude actually seen by the fee model.

Coverage gaps are reported but are **not** failures: an hour with no swaps is a
real, quiet hour, not missing data. They matter because bar counts differ across
pools, which changes how often a strategy gets to make a rebalance decision --
which the hourly reindex step addresses.

Usage
-----
    clmm-check data                       # every registered pool with a file
    clmm-check data --pool dai_usdc_001   # one pool
    clmm-check data --start 2023-07-01 --end 2026-06-01
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from clmm_bench.data._paths import DATA_DIR

from .clean import flag_price_spikes
from .pools import POOL_REGISTRY, get_pool

REQUIRED_BASE = ("ts", "price_open", "price_high", "price_low", "price_close",
                 "liquidity_close")
VOLUME_FIELDS = ("volume_numeraire", "volume_usdc")

FAIL, WARN, OK = "FAIL", "WARN", "ok"


class Finding:
    """One audit observation. Only ``FAIL`` affects the exit code."""

    __slots__ = ("level", "text")

    def __init__(self, level: str, text: str) -> None:
        self.level = level
        self.text = text

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Finding({self.level}, {self.text!r})"


def default_path(pool_key: str, granularity: str = "hour") -> Path:
    """Where ``clmm-fetch`` writes the merged file for this pool."""
    return DATA_DIR / f"{pool_key}_{granularity}.parquet"


def audit_frame(df, pool, granularity: str = "hour") -> List[Finding]:
    """Audit an already-loaded bars DataFrame against its :class:`PoolSpec`.

    Split out from :func:`audit_pool` so it is testable without touching disk.
    """
    import pandas as pd

    out: List[Finding] = []

    # --- schema -------------------------------------------------------------
    missing = [c for c in REQUIRED_BASE if c not in df.columns]
    volume_field = next((c for c in VOLUME_FIELDS if c in df.columns), None)
    if volume_field is None:
        missing.append(" or ".join(VOLUME_FIELDS))
    if missing:
        out.append(Finding(FAIL, f"missing columns: {', '.join(missing)}"))
        return out  # nothing else is meaningful without the schema

    # --- timestamps ---------------------------------------------------------
    ts = pd.to_datetime(df["ts"], utc=True)
    n_dupes = int(ts.duplicated().sum())
    if n_dupes:
        out.append(Finding(FAIL, f"{n_dupes:,} duplicate timestamps"))
    if not ts.is_monotonic_increasing:
        out.append(Finding(WARN, "timestamps not sorted (the reader sorts, but check the merge)"))

    out.append(Finding(OK, f"{len(df):,} bars  {ts.min()}  ->  {ts.max()}"))

    # --- coverage -----------------------------------------------------------
    if granularity == "hour" and len(ts) > 1:
        span_hours = int((ts.max() - ts.min()).total_seconds() // 3600) + 1
        present = len(ts.drop_duplicates())
        pct = 100.0 * present / span_hours if span_hours else 0.0
        gaps = ts.sort_values().diff().dropna()
        n_gaps = int((gaps > pd.Timedelta("1h")).sum())
        worst = gaps.max() if len(gaps) else pd.Timedelta(0)
        level = OK if pct >= 95.0 else WARN
        out.append(Finding(
            level,
            f"coverage {present:,}/{span_hours:,} hours ({pct:.1f}%)  "
            f"gaps>1h: {n_gaps:,}  worst gap: {worst}"
        ))

    # --- price --------------------------------------------------------------
    price_cols = ["price_open", "price_high", "price_low", "price_close"]
    prices = df[price_cols]
    n_bad = int((~prices.map(lambda v: pd.notna(v) and v > 0)).any(axis=1).sum())
    if n_bad:
        out.append(Finding(FAIL, f"{n_bad:,} bars with a null/non-positive price"))

    ohlc_broken = int((
        (df["price_low"] > df[["price_open", "price_close"]].min(axis=1))
        | (df["price_high"] < df[["price_open", "price_close"]].max(axis=1))
    ).sum())
    if ohlc_broken:
        out.append(Finding(FAIL, f"{ohlc_broken:,} bars where low>open/close or high<open/close"))

    lo, hi = float(df["price_close"].min()), float(df["price_close"].max())
    unit = f"{pool.token1}/{pool.token0}"
    band = getattr(pool, "price_sanity", None)
    if band is None:
        out.append(Finding(WARN, f"price_close {lo:,.6g} .. {hi:,.6g} {unit}  "
                                 f"(no price_sanity band set -- decimals unguarded)"))
    else:
        blo, bhi = band
        outside = int(((df["price_close"] < blo) | (df["price_close"] > bhi)).sum())
        if outside:
            out.append(Finding(
                FAIL,
                f"{outside:,} bars outside the sanity band [{blo:g}, {bhi:g}] {unit} "
                f"-- observed {lo:,.6g} .. {hi:,.6g}. THIS IS THE SIGNATURE OF WRONG "
                f"decimals0/decimals1 OR invert_price."
            ))
        else:
            out.append(Finding(OK, f"price_close {lo:,.6g} .. {hi:,.6g} {unit}  "
                                   f"(inside [{blo:g}, {bhi:g}])"))

    # WARN, not FAIL: the raw file legitimately contains these single-swap
    # dislocations; clean.py removes them. 
    if granularity == "hour":
        spikes = flag_price_spikes(df)
        if band is not None:
            blo, bhi = band
            spikes = spikes & df["price_close"].between(blo, bhi)
        n_spikes = int(spikes.sum())
        if n_spikes:
            worst = float(df.loc[spikes, "price_close"].max())
            out.append(Finding(
                WARN,
                f"{n_spikes:,} thin-liquidity spike bar(s) (>30% off 24h median in a "
                f"low-swap hour, worst {worst:,.6g} {unit}) -- clean.py drops these"
            ))

    # --- volume -------------------------------------------------------------
    vol = df[volume_field]
    n_bad_vol = int((~vol.map(lambda v: pd.notna(v) and v >= 0)).sum())
    if n_bad_vol:
        out.append(Finding(FAIL, f"{n_bad_vol:,} bars with null/negative {volume_field}"))
    else:
        out.append(Finding(OK, f"{volume_field}: total {vol.sum():,.6g} {pool.token1}, "
                               f"median/bar {vol.median():,.6g}"))

    # --- liquidity ----------------------------------------------------------
    liq = df["liquidity_close"]
    n_bad_liq = int((~liq.map(lambda v: pd.notna(v) and v > 0)).sum())
    if n_bad_liq:
        out.append(Finding(FAIL, f"{n_bad_liq:,} bars with null/non-positive liquidity_close"))
    scale = getattr(pool, "liquidity_scale", 1.0)
    out.append(Finding(OK, f"active_liquidity (scaled x{scale:g}): median "
                           f"{float(liq.median()) * scale:,.6g}"))

    return out


def audit_pool(pool_key: str, granularity: str = "hour",
               start: Optional[str] = None, end: Optional[str] = None) -> List[Finding]:
    """Load this pool's merged Parquet and audit it."""
    import pandas as pd

    pool = get_pool(pool_key)
    path = default_path(pool_key, granularity)
    if not path.exists():
        return [Finding(WARN, f"no file at {path} -- not fetched yet")]

    df = pd.read_parquet(path)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"], utc=True)
        if start is not None:
            df = df[df["ts"] >= pd.Timestamp(start, tz="UTC")]
        if end is not None:
            df = df[df["ts"] < pd.Timestamp(end, tz="UTC")]
        df = df.sort_values("ts").reset_index(drop=True)
    if df.empty:
        return [Finding(FAIL, f"{path.name}: no bars in the requested window")]
    return audit_frame(df, pool, granularity)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="clmm-check data",
        description="Integrity audit of fetched Parquet bars.",
    )
    p.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY),
                   help="audit only this pool (repeatable; default: all with a file)")
    p.add_argument("--granularity", default="hour", choices=["hour", "day"])
    p.add_argument("--start", help="restrict the audit window (inclusive, UTC)")
    p.add_argument("--end", help="restrict the audit window (exclusive, UTC)")
    args = p.parse_args(argv)

    try:
        import pandas  # noqa: F401
    except ImportError:
        print('ERROR: the data audit needs pandas + pyarrow. Run: pip install -e ".[dune]"')
        return 1

    keys = args.pool or [
        k for k in sorted(POOL_REGISTRY) if default_path(k, args.granularity).exists()
    ]
    if not keys:
        print(f"No fetched Parquet found in {DATA_DIR}. Run clmm-fetch first.")
        return 1

    failed = 0
    for key in keys:
        pool = get_pool(key)
        print(f"\n--- {pool.label}  [{key}] ---")
        for f in audit_pool(key, args.granularity, args.start, args.end):
            marker = {FAIL: "  ✗ FAIL", WARN: "  ! warn", OK: "  ✓"}[f.level]
            print(f"{marker}  {f.text}")
            failed += f.level == FAIL

    print(f"\n{'=' * 46}")
    if failed:
        print(f"{failed} FAILURE(S) -- do not use this data until resolved.")
        return 1
    print(f"All {len(keys)} pool(s) passed.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
