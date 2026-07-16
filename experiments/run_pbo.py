"""E3 -- Probability of Backtest Overfitting (PBO) via CSCV, per study pool.

A **complement** to the walk-forward evaluation, not a replacement for it. CSCV
draws its train/test blocks from across the whole span, so it tests *exchangeable-
time* overfitting and is structurally blind to the forward-time regime shift that
the walk-forward runner already penalises. Reported alongside the walk-forward OOS
gaps, with that caveat stated, it answers a narrower question: holding time
exchangeable, does the in-sample-best reset-strategy config keep its rank
out-of-sample?

Design (after an adversarial review of an earlier monthly-mean version, which was a
degeneracy -- one number per month makes each block score a slice of a single
cumulative path and pins the degradation slope near an arithmetic constant):

* For each pool, run every config **once, continuously, over the full window** and
  slice its *daily* total-wealth return series (``config_daily_returns``). This
  yields a dense ``(days x configs)`` matrix -- hundreds of observations, so the
  block statistics are meaningful and the complementary-sum artifact is gone.
* ``pbo_mean`` is the headline CSCV number: the block statistic is the mean daily
  return, monotone with the ``total_return`` objective the grid is *selected* on
  (matching the statistic to the selection objective). It is provably invariant to
  netting out a common per-day benchmark, so it is already a pure cross-config test.
* ``pbo_sharpe`` repeats it with a Sharpe block statistic (robustness), and
  ``pbo_sharpe_neutral`` does so on returns with the per-day cross-config mean
  removed -- stripping the shared price beta to see whether any selectable edge
  survives once the configs no longer simply ride the same path.

The volatility-ladder reading (D-017) is interpreted *with* the walk-forward result,
never as a standalone refutation of it.

Run from the repository root::

    python experiments/run_pbo.py --output-dir experiments/results/full_window
    python experiments/run_pbo.py --n-splits 16
"""

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from clmm_bench import HistoricalParquetSource
from clmm_bench.data.pools import POOL_REGISTRY, get_pool
from clmm_bench.evaluation import config_daily_returns, default_reset_grid, pbo
from clmm_bench.evaluation.cscv import PBOResult


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPOSITORY_ROOT / "data"
CLEAN_DATA_DIR = DATA_DIR / "clean"
RESULTS_DIR = REPOSITORY_ROOT / "experiments" / "results" / "pbo"
DEFAULT_GRANULARITY = "hour"
MAIN_STUDY_POOLS = (
    "dai_usdc_001",
    "usdc_weth_005",
    "usdc_weth_030",
    "wbtc_weth_005",
    "wsteth_weth_001",
)
DEFAULT_START = "2023-07-01T00:00:00Z"
DEFAULT_END = "2026-06-01T00:00:00Z"


@dataclass(frozen=True)
class PoolPBO:
    """The CSCV variants computed for one pool."""

    pool_key: str
    n_obs: int
    n_configs: int
    n_splits: int
    pbo_mean: PBOResult
    pbo_sharpe: PBOResult
    pbo_sharpe_neutral: PBOResult


def default_data_dir() -> Path:
    """Prefer cleaned analysis files when available (mirrors run_evaluation)."""
    if CLEAN_DATA_DIR.is_dir() and any(CLEAN_DATA_DIR.glob("*.parquet")):
        return CLEAN_DATA_DIR
    return DATA_DIR


def data_path_for_pool(pool_key: str, granularity: str, data_dir: Optional[Path]) -> Path:
    """Return the expected local Parquet path for ``pool_key``."""
    get_pool(pool_key)
    base = default_data_dir() if data_dir is None else Path(data_dir)
    return base / "{}_{}.parquet".format(pool_key, granularity)


def daily_return_matrix(
    pool_key: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    data_dir: Optional[Path] = None,
    granularity: str = DEFAULT_GRANULARITY,
    quick: bool = False,
    initial_capital: float = 10_000.0,
    rebalance_cost_pct: float = 0.0005,
) -> Tuple[List[List[float]], Tuple[str, ...]]:
    """Return the ``(day x config)`` daily-return matrix and the config names.

    Every config runs on the same bars, so their daily series share calendar days
    and are row-aligned.
    """
    pool_spec = get_pool(pool_key)
    data_path = data_path_for_pool(pool_key, granularity, data_dir)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)
    configs = default_reset_grid(quick)
    config_names = tuple(config.name for config in configs)
    liquidity_scale = getattr(pool_spec, "liquidity_scale", 1.0)
    reindex = "hour" if granularity == "hour" else None
    pool = pool_spec.to_pool()

    def source_factory():
        return HistoricalParquetSource(
            str(data_path), liquidity_scale=liquidity_scale,
            start=start, end=end, reindex=reindex,
        )

    series = [
        config_daily_returns(
            source_factory, config, pool,
            initial_capital=initial_capital, rebalance_cost_pct=rebalance_cost_pct,
        )
        for config in configs
    ]
    lengths = {len(s) for s in series}
    if len(lengths) != 1:
        raise ValueError("configs produced misaligned daily series: lengths {}".format(sorted(lengths)))
    n_days = lengths.pop()
    if n_days == 0:
        raise ValueError("no daily observations in [{}, {})".format(start, end))
    matrix = [[series[n][t] for n in range(len(series))] for t in range(n_days)]
    return matrix, config_names


def market_neutral(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """Subtract each row's cross-config mean -- removes the shared price factor."""
    neutral = []
    for row in matrix:
        bar_mean = sum(row) / len(row)
        neutral.append([value - bar_mean for value in row])
    return neutral


def run_pool_pbo(
    pool_key: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    n_splits: int = 16,
    data_dir: Optional[Path] = None,
    granularity: str = DEFAULT_GRANULARITY,
    quick: bool = False,
) -> PoolPBO:
    """Compute the mean, Sharpe, and market-neutral Sharpe CSCV for one pool."""
    matrix, config_names = daily_return_matrix(
        pool_key, start=start, end=end, data_dir=data_dir,
        granularity=granularity, quick=quick,
    )
    if n_splits > len(matrix):
        raise ValueError(
            "n_splits ({}) exceeds the {} daily observations".format(n_splits, len(matrix))
        )
    neutral = market_neutral(matrix)
    return PoolPBO(
        pool_key=pool_key,
        n_obs=len(matrix),
        n_configs=len(config_names),
        n_splits=n_splits,
        pbo_mean=pbo(matrix, n_splits=n_splits, statistic="mean"),
        pbo_sharpe=pbo(matrix, n_splits=n_splits, statistic="sharpe"),
        pbo_sharpe_neutral=pbo(neutral, n_splits=n_splits, statistic="sharpe"),
    )


def write_outputs(rows: Sequence[PoolPBO], output_dir: Path, config: dict) -> None:
    """Persist pbo.csv (one row per pool) + per-pool mean-CSCV split logits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pbo_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fieldnames = [
        "pool", "n_obs", "n_configs", "n_splits", "n_combinations",
        "pbo_mean", "pbo_sharpe", "pbo_sharpe_neutral",
        "prob_oos_loss", "degradation_slope_sharpe", "n_degenerate_mean",
    ]
    with (output_dir / "pbo.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "pool": row.pool_key,
                "n_obs": row.n_obs,
                "n_configs": row.n_configs,
                "n_splits": row.n_splits,
                "n_combinations": row.pbo_mean.n_combinations,
                "pbo_mean": row.pbo_mean.pbo,
                "pbo_sharpe": row.pbo_sharpe.pbo,
                "pbo_sharpe_neutral": row.pbo_sharpe_neutral.pbo,
                "prob_oos_loss": row.pbo_mean.prob_oos_loss,
                "degradation_slope_sharpe": row.pbo_sharpe.degradation_slope,
                "n_degenerate_mean": row.pbo_mean.n_degenerate,
            })
    for row in rows:
        result = row.pbo_mean
        with (output_dir / "pbo_{}_logits.csv".format(row.pool_key)).open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["split", "logit", "is_performance", "oos_performance"])
            for index, (lam, is_perf, oos_perf) in enumerate(
                zip(result.logits, result.is_performance, result.oos_performance)
            ):
                writer.writerow([index, lam, is_perf, oos_perf])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY),
                        help="pool key to evaluate; repeatable (default: 5 main pools)")
    parser.add_argument("--data-dir", type=Path,
                        help="directory containing <pool>_<granularity>.parquet")
    parser.add_argument("--granularity", default=DEFAULT_GRANULARITY, choices=["hour", "day"])
    parser.add_argument("--start", default=DEFAULT_START, help="inclusive UTC start")
    parser.add_argument("--end", default=DEFAULT_END, help="exclusive UTC end")
    parser.add_argument("--n-splits", type=int, default=16,
                        help="number of CSCV blocks S, even (default: 16)")
    parser.add_argument("--quick", action="store_true",
                        help="use the small 4-config grid for a fast smoke run")
    parser.add_argument("--output-dir", type=Path,
                        help="directory for pbo.csv + logits; default: results/pbo/<utc stamp>")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pools = tuple(args.pool) if args.pool else MAIN_STUDY_POOLS
    data_dir = args.data_dir or default_data_dir()
    output_dir = args.output_dir or (RESULTS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

    print("CLMM-Bench PBO / CSCV (daily returns; complement to walk-forward)", flush=True)
    print("results: {}".format(output_dir), flush=True)
    print("pools: {}  n_splits: {}".format(len(pools), args.n_splits), flush=True)
    print("", flush=True)

    rows: List[PoolPBO] = []
    try:
        for index, pool_key in enumerate(pools, start=1):
            print("[{}/{}] {} ...".format(index, len(pools), pool_key), flush=True)
            row = run_pool_pbo(
                pool_key, start=args.start, end=args.end, n_splits=args.n_splits,
                data_dir=data_dir, granularity=args.granularity, quick=args.quick,
            )
            rows.append(row)
            print("  n_obs={}  PBO(mean)={:.4f}  PBO(sharpe)={:.4f}  "
                  "PBO(sharpe,neutral)={:.4f}".format(
                      row.n_obs, row.pbo_mean.pbo, row.pbo_sharpe.pbo,
                      row.pbo_sharpe_neutral.pbo), flush=True)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    config = {
        "pools": list(pools), "data_dir": str(data_dir), "granularity": args.granularity,
        "start": args.start, "end": args.end, "n_splits": args.n_splits,
        "quick": args.quick, "observation": "daily", "primary_statistic": "mean",
    }
    write_outputs(rows, output_dir, config)
    print("\nsaved artifacts: {}".format(output_dir), flush=True)
    print("\npool                  PBO(mean)  PBO(sharpe)  PBO(sharpe,neutral)")
    for row in rows:
        print("{:20}  {:.4f}     {:.4f}       {:.4f}".format(
            row.pool_key, row.pbo_mean.pbo, row.pbo_sharpe.pbo, row.pbo_sharpe_neutral.pbo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
