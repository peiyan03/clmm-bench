"""Historical baseline experiment for CLMM-Bench.

Runs the current strategy set over the fetched ETH/USDC 0.05% hourly dataset
under common capital and transaction-cost assumptions. This establishes the
full-period baseline before market-regime classification or fee-model
sensitivity analysis is added.

Run from the repository root::

    python experiments/run_historical.py
    python experiments/run_historical.py --start 2025-01-01 --end 2026-01-01
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

from clmm_bench import (
    HistoricalParquetSource,
    PassiveStrategy,
    ResetStrategy,
    SimulationEngine,
    Strategy,
    metrics,
)
from clmm_bench.data.clients.pools import USDC_WETH_005


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = REPOSITORY_ROOT / "data" / "usdc_weth_005_hour.parquet"


@dataclass(frozen=True)
class BenchmarkResult:
    """Headline metrics for one strategy run."""

    name: str
    bars: int
    total_return: float
    fee_income: float
    principal_vs_hodl: float
    rebalance_costs: float
    time_in_range: float
    rebalances: int


STRATEGIES: Sequence[Tuple[str, Callable[[], Strategy]]] = (
    ("Passive wide (width=0.5)", lambda: PassiveStrategy(width=0.5)),
    ("Passive narrow (width=0.1)", lambda: PassiveStrategy(width=0.1)),
    ("Reset narrow (width=0.1)", lambda: ResetStrategy(width=0.1)),
)


def run_strategy(
    name: str,
    strategy: Strategy,
    data_path: Path,
    initial_capital: float,
    rebalance_cost_pct: float,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> BenchmarkResult:
    """Run one strategy over a fresh replay of the requested historical window."""
    source = HistoricalParquetSource(
        str(data_path),
        liquidity_scale=USDC_WETH_005.liquidity_scale,
        start=start,
        end=end,
    )
    records = SimulationEngine(
        source,
        strategy,
        USDC_WETH_005.to_pool(),
        initial_capital=initial_capital,
        rebalance_cost_pct=rebalance_cost_pct,
    ).run()
    if not records:
        raise ValueError("historical window contains no market bars")

    return BenchmarkResult(
        name=name,
        bars=len(records),
        total_return=metrics.total_return(records, initial_capital),
        fee_income=metrics.fee_income(records),
        principal_vs_hodl=metrics.principal_vs_hodl(records),
        rebalance_costs=metrics.rebalance_costs(records),
        time_in_range=metrics.time_in_range(records),
        rebalances=metrics.rebalance_count(records),
    )


def run_benchmark(
    data_path: Path = DEFAULT_DATA_PATH,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> Sequence[BenchmarkResult]:
    """Run every baseline strategy with identical data and assumptions."""
    return [
        run_strategy(
            name,
            strategy_factory(),
            data_path,
            initial_capital,
            rebalance_cost_pct,
            start,
            end,
        )
        for name, strategy_factory in STRATEGIES
    ]


def print_results(
    results: Sequence[BenchmarkResult],
    data_path: Path,
    initial_capital: float,
    rebalance_cost_pct: float,
    start: Optional[str],
    end: Optional[str],
) -> None:
    """Print the baseline assumptions and headline metrics."""
    window = "{} to {}".format(start or "dataset start", end or "dataset end")
    print("CLMM-Bench historical baseline | {}".format(USDC_WETH_005.label))
    print("  data              : {}".format(data_path))
    print("  window            : {}".format(window))
    print("  initial capital   : {:,.2f} USDC".format(initial_capital))
    print("  rebalance cost    : {:.4%}".format(rebalance_cost_pct))

    for result in results:
        print("\n" + result.name)
        print("  bars              : {:,}".format(result.bars))
        print("  total return      : {:+.2%}".format(result.total_return))
        print("  fee income        : {:,.2f} USDC".format(result.fee_income))
        print("  principal vs HODL : {:+.2%}".format(result.principal_vs_hodl))
        print("  rebalance costs   : {:,.2f} USDC".format(result.rebalance_costs))
        print("  time in range     : {:.2%}".format(result.time_in_range))
        print("  rebalances        : {}".format(result.rebalances))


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

    print_results(
        results,
        args.data,
        args.capital,
        args.rebalance_cost_pct,
        args.start,
        args.end,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
