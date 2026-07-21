"""E6 -- Deflated Sharpe Ratio per study pool.

For each pool we search the same 30-config reset grid, pick the grid winner (the
config with the highest full-window return -- the ``total_return`` objective the
walk-forward runner selects on), and ask: is its Sharpe still significant once we
correct for having searched 30 trials and for the non-normality of LP returns?

The DSR (Bailey & Lopez de Prado 2014) answers exactly that. A high full-sample
Sharpe that collapses to a low DSR is direct evidence that the reported winner is a
multiple-testing artifact -- the same D-015 thesis the PBO and walk-forward attack
from other angles.

Reuses the PBO runner's dense daily-return matrix (one continuous full-window run
per config), so the winner's daily series and the 30 trial Sharpes are all on the
same footing. Run from the repository root::

    python experiments/run_dsr.py --output-dir experiments/results/full_window
"""

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from clmm_bench.data.pools import POOL_REGISTRY
from clmm_bench.data._paths import REPO_ROOT, default_data_dir
from clmm_bench.analysis.metrics import compound_return as _cumulative_return, effective_n
from clmm_bench.analysis.evaluation import MAIN_STUDY_POOLS, STUDY_END, STUDY_START
from clmm_bench.analysis.evaluation.capital import add_capital_args, resolver_from_args
from clmm_bench.analysis.evaluation.dsr_study import PoolDSR, run_pool_dsr
from clmm_bench.analysis.reporting.bundle import write_dsr_bundle as write_outputs

DAYS_PER_YEAR = 365.0
DEFAULT_START = STUDY_START
DEFAULT_END = STUDY_END
RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "dsr"



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY),
                        help="pool key; repeatable (default: 5 main pools)")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--granularity", default="hour", choices=["hour", "day"])
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--quick", action="store_true")
    add_capital_args(parser)
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pools = tuple(args.pool) if args.pool else MAIN_STUDY_POOLS
    data_dir = args.data_dir or default_data_dir()
    output_dir = args.output_dir or (RESULTS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

    print("CLMM-Bench Deflated Sharpe Ratio", flush=True)
    print("results: {}\npools: {}\n".format(output_dir, len(pools)), flush=True)

    resolver = resolver_from_args(args, data_dir)
    per_pool_capital = []
    rows: List[PoolDSR] = []
    try:
        for index, pool_key in enumerate(pools, start=1):
            print("[{}/{}] {} ...".format(index, len(pools), pool_key), flush=True)
            cap = resolver.resolve(pool_key)
            per_pool_capital.append(cap.as_config())
            print("  capital={:.6g} {}  gas={:.6g} {}".format(
                cap.initial_capital, cap.numeraire, cap.rebalance_gas_cost, cap.numeraire), flush=True)
            row = run_pool_dsr(
                pool_key, start=args.start, end=args.end,
                data_dir=data_dir, granularity=args.granularity, quick=args.quick,
                initial_capital=cap.initial_capital,
                rebalance_gas_cost=cap.rebalance_gas_cost,
            )
            rows.append(row)
            print("  winner={}  SR(ann,naive)={:+.4f}  AC1={:+.3f}  DSR={:.4f}  "
                  "DSR(N_eff={:.1f})={:.4f}".format(
                      row.selected_config, row.result.sharpe * math.sqrt(DAYS_PER_YEAR),
                      row.lag1_autocorr, row.result.dsr, row.effective_n,
                      row.dsr_effective_n), flush=True)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    config = {
        "pools": list(pools), "data_dir": str(data_dir), "granularity": args.granularity,
        "start": args.start, "end": args.end, "quick": args.quick, "observation": "daily",
        "capital_usd": args.capital_usd, "gas_frac": args.gas_frac,
        "capital_override": args.capital, "gas_override": args.rebalance_gas_cost,
        "per_pool_capital": per_pool_capital,
    }
    write_outputs(rows, output_dir, config)
    print("\nsaved artifacts: {}".format(output_dir), flush=True)
    print("\npool                  SR(ann,naive)  AC1     DSR(N=30)  DSR(N_eff)")
    for row in rows:
        print("{:20}  {:+11.4f}  {:+.3f}  {:9.4f}  {:.4f}".format(
            row.pool_key, row.result.sharpe * math.sqrt(DAYS_PER_YEAR),
            row.lag1_autocorr, row.result.dsr, row.dsr_effective_n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
