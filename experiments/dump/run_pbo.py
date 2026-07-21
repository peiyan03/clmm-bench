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
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from clmm_bench.data.pools import POOL_REGISTRY
from clmm_bench.data._paths import REPO_ROOT, default_data_dir
from clmm_bench.analysis.evaluation import (
    MAIN_STUDY_POOLS,
    STUDY_END,
    STUDY_START,
    daily_return_matrix,
    market_neutral,
)
from clmm_bench.analysis.evaluation.capital import add_capital_args, resolver_from_args
from clmm_bench.analysis.evaluation.pbo_study import PoolPBO, run_pool_pbo
from clmm_bench.analysis.reporting.bundle import write_pbo_bundle as write_outputs


RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "pbo"
DEFAULT_GRANULARITY = "hour"
DEFAULT_START = STUDY_START
DEFAULT_END = STUDY_END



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
    add_capital_args(parser)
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

    resolver = resolver_from_args(args, data_dir)
    per_pool_capital = []
    rows: List[PoolPBO] = []
    try:
        for index, pool_key in enumerate(pools, start=1):
            print("[{}/{}] {} ...".format(index, len(pools), pool_key), flush=True)
            cap = resolver.resolve(pool_key)
            per_pool_capital.append(cap.as_config())
            print("  capital={:.6g} {}  gas={:.6g} {}".format(
                cap.initial_capital, cap.numeraire, cap.rebalance_gas_cost, cap.numeraire), flush=True)
            row = run_pool_pbo(
                pool_key, start=args.start, end=args.end, n_splits=args.n_splits,
                data_dir=data_dir, granularity=args.granularity, quick=args.quick,
                initial_capital=cap.initial_capital,
                rebalance_gas_cost=cap.rebalance_gas_cost,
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
        "capital_usd": args.capital_usd, "gas_frac": args.gas_frac,
        "capital_override": args.capital, "gas_override": args.rebalance_gas_cost,
        "per_pool_capital": per_pool_capital,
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
