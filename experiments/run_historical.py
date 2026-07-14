"""Historical baseline experiment for CLMM-Bench.

Runs the current strategy set over the fetched ETH/USDC 0.05% hourly dataset
under common capital and transaction-cost assumptions, and prints the full metric
panel side by side. This establishes the full-period baseline before market-regime
classification or fee-model sensitivity analysis is added.

The heavy lifting lives in the library: :func:`clmm_bench.evaluation.compare_strategies`
computes the panel; :func:`clmm_bench.reporting.comparison_table` presents it.

Run from the repository root::

    python experiments/run_historical.py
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
from clmm_bench.data.pools import USDC_WETH_005
from clmm_bench.evaluation import StrategyResult, compare_strategies
from clmm_bench.reporting import comparison_table


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = REPOSITORY_ROOT / "data" / "usdc_weth_005_hour.parquet"


STRATEGIES: Sequence[Tuple[str, Callable[[], Strategy]]] = (
    ("Passive wide (width=0.5)", lambda: PassiveStrategy(width=0.5)),
    ("Passive narrow (width=0.1)", lambda: PassiveStrategy(width=0.1)),
    ("Reset narrow (width=0.1)", lambda: ResetStrategy(width=0.1)),
)


def run_benchmark(
    data_path: Path = DEFAULT_DATA_PATH,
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
    data_path = Path(data_path)

    def source_factory() -> HistoricalParquetSource:
        return HistoricalParquetSource(
            str(data_path),
            liquidity_scale=USDC_WETH_005.liquidity_scale,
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
        USDC_WETH_005.to_pool(),
        initial_capital=initial_capital,
        rebalance_cost_pct=rebalance_cost_pct,
        periods_per_year=periods_per_year,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line interface for reproducible historical runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="historical Parquet path")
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
    if not args.data.is_file():
        parser.error("historical data file not found: {}".format(args.data))

    try:
        results = run_benchmark(
            data_path=args.data,
            initial_capital=args.capital,
            rebalance_cost_pct=args.rebalance_cost_pct,
            start=args.start,
            end=args.end,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    window = "{} to {}".format(args.start or "dataset start", args.end or "dataset end")
    print("CLMM-Bench historical baseline | {}".format(USDC_WETH_005.label))
    print("  data    : {}".format(args.data))
    print("  window  : {}".format(window))
    print("  capital : {:,.2f} USDC   rebalance cost : {:.4%}".format(args.capital, args.rebalance_cost_pct))
    print()
    print(comparison_table(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
