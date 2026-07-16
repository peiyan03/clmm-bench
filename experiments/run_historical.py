"""Historical baseline experiment for CLMM-Bench.

Runs the current strategy set over one fetched hourly pool dataset under common
capital and transaction-cost assumptions, and prints the full metric panel side
by side. Cleaned files under ``data/clean`` are preferred when present, while the
raw merged files remain available through ``--data-dir data`` or ``--data``.

The heavy lifting lives in the library: :func:`clmm_bench.evaluation.compare_strategies`
computes the panel; :func:`clmm_bench.reporting.comparison_table` presents it.

Run from the repository root::

    python experiments/run_historical.py
    python experiments/run_historical.py --pool wsteth_weth_001
    python experiments/run_historical.py --start 2025-01-01 --end 2026-01-01
"""

import argparse
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

from clmm_bench import (
    HistoricalParquetSource,
    PassiveStrategy,
    ResetStrategy,
    Strategy,
    metrics,
)
from clmm_bench.data.pools import POOL_REGISTRY, PoolSpec, get_pool
from clmm_bench.evaluation import StrategyResult, compare_strategies
from clmm_bench.reporting import comparison_table


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY_ROOT / "data"
CLEAN_DATA_DIR = DATA_DIR / "clean"
DEFAULT_POOL = "usdc_weth_005"
DEFAULT_GRANULARITY = "hour"


STRATEGIES: Sequence[Tuple[str, Callable[[], Strategy]]] = (
    ("Passive wide (width=0.5)", lambda: PassiveStrategy(width=0.5)),
    ("Passive narrow (width=0.1)", lambda: PassiveStrategy(width=0.1)),
    ("Reset narrow (width=0.1)", lambda: ResetStrategy(width=0.1)),
)


def default_data_dir() -> Path:
    """Prefer cleaned analysis files when the clean directory has data."""
    if CLEAN_DATA_DIR.is_dir() and any(CLEAN_DATA_DIR.glob("*.parquet")):
        return CLEAN_DATA_DIR
    return DATA_DIR


def data_path_for_pool(
    pool_key: str = DEFAULT_POOL,
    granularity: str = DEFAULT_GRANULARITY,
    data_dir: Optional[Path] = None,
) -> Path:
    """Return the expected Parquet path for a registered pool."""
    get_pool(pool_key)
    base = default_data_dir() if data_dir is None else Path(data_dir)
    return base / "{}_{}.parquet".format(pool_key, granularity)


def run_benchmark(
    data_path: Optional[Path] = None,
    pool_key: str = DEFAULT_POOL,
    data_dir: Optional[Path] = None,
    granularity: str = DEFAULT_GRANULARITY,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Sequence[StrategyResult]:
    """Run every baseline strategy over the historical window, common assumptions.

    Annualisation for the risk metrics is derived from the dataset filename (the
    ``<poolkey>_<granularity>`` convention); falls back to hourly for a
    non-standard name.
    """
    pool_spec = get_pool(pool_key)
    data_path = (
        data_path_for_pool(pool_key, granularity, data_dir)
        if data_path is None
        else Path(data_path)
    )

    def source_factory() -> HistoricalParquetSource:
        return HistoricalParquetSource(
            str(data_path),
            liquidity_scale=getattr(pool_spec, "liquidity_scale", 1.0),
            start=start,
            end=end,
        )

    try:
        periods_per_year = metrics.periods_per_year_from_dataset(data_path.name)
    except ValueError:
        periods_per_year = metrics.HOURLY_PERIODS_PER_YEAR

    return compare_strategies(
        source_factory,
        STRATEGIES,
        pool_spec.to_pool(),
        initial_capital=initial_capital,
        rebalance_cost_pct=rebalance_cost_pct,
        periods_per_year=periods_per_year,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface for reproducible historical runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default=DEFAULT_POOL, choices=sorted(POOL_REGISTRY),
                        help="registered pool key")
    parser.add_argument("--granularity", default=DEFAULT_GRANULARITY, choices=["hour", "day"])
    parser.add_argument("--data-dir", type=Path,
                        help="directory containing <pool>_<granularity>.parquet; "
                             "defaults to data/clean when available, otherwise data")
    parser.add_argument("--data", type=Path,
                        help="explicit historical Parquet path; overrides --pool/--data-dir path resolution")
    parser.add_argument("--start", help="inclusive UTC start date/time")
    parser.add_argument("--end", help="exclusive UTC end date/time")
    parser.add_argument("--capital", type=float, default=10_000.0, help="initial capital in USDC")
    parser.add_argument(
        "--rebalance-cost-pct",
        type=float,
        default=0.0005,
        help="fraction of principal charged per rebalance",
    )
    return parser


def main(argv=None) -> int:
    """Run the historical baseline from command-line arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    data_path = (
        data_path_for_pool(args.pool, args.granularity, args.data_dir)
        if args.data is None
        else args.data
    )
    if not data_path.is_file():
        parser.error("historical data file not found: {}".format(data_path))
    pool_spec: PoolSpec = get_pool(args.pool)

    try:
        results = run_benchmark(
            data_path=data_path,
            pool_key=args.pool,
            granularity=args.granularity,
            initial_capital=args.capital,
            rebalance_cost_pct=args.rebalance_cost_pct,
            start=args.start,
            end=args.end,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    window = "{} to {}".format(args.start or "dataset start", args.end or "dataset end")
    print("CLMM-Bench historical baseline | {}".format(pool_spec.label))
    print("  pool    : {}".format(args.pool))
    print("  data    : {}".format(data_path))
    print("  window  : {}".format(window))
    print("  capital : {:,.2f} {}   rebalance cost : {:.4%}".format(
        args.capital,
        pool_spec.token1,
        args.rebalance_cost_pct,
    ))
    print()
    print(comparison_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
