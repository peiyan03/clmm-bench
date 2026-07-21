"""E7 -- Regime-conditioned optimal width + Predictable Loss mechanism.

This is the *explanation* layer of the D-015 audit. It shows, per pool:

1. **The in-sample-optimal range width moves with the volatility regime.** For each
   Theil-Sen-classified calendar window (bull / bear / chop), we search the reset
   grid and record the width that wins in that window. If the winning width differs
   across regimes, then a width chosen in one regime is not the width that would be
   chosen in another -- which is exactly why walk-forward ranking is unstable.

2. **Predictable Loss explains why it moves.** PL ~ -capital * realised_variance /
   (2 * width) (Cartea et al. 2024): in a high-variance window the short-gamma drag
   is larger, so the optimum shifts to a wider, less-concentrated range to cut PL.
   We report predicted PL per window and its correlation with the position's
   *realised* divergence loss -- if they track, the mechanism holds on real data.

Run from the repository root::

    python experiments/run_regime_pl.py --output-dir experiments/results/full_window
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import List

from clmm_bench.data.pools import POOL_REGISTRY
from clmm_bench.data._paths import REPO_ROOT, default_data_dir
from clmm_bench.analysis.evaluation import MAIN_STUDY_POOLS, STUDY_END, STUDY_START
from clmm_bench.analysis.evaluation.capital import add_capital_args, resolver_from_args
from clmm_bench.analysis.evaluation.regime_study import (
    WindowRow,
    analyse_pool,
    pool_significance,
    summarise,
)
from clmm_bench.analysis.reporting.bundle import write_regime_bundle as write_outputs

DEFAULT_START = STUDY_START
DEFAULT_END = STUDY_END
RESULTS_DIR = REPO_ROOT / "experiments" / "results" / "regime_pl"



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--granularity", default="hour", choices=["hour", "day"])
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--frequency", default="month", choices=["month", "quarter"])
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

    print("CLMM-Bench regime-conditioned optimal width + Predictable Loss", flush=True)
    print("results: {}\npools: {}  window: {}\n".format(output_dir, len(pools), args.frequency), flush=True)

    resolver = resolver_from_args(args, data_dir)
    per_pool_capital = []
    all_rows: List[WindowRow] = []
    try:
        for index, pool_key in enumerate(pools, start=1):
            print("[{}/{}] {} ...".format(index, len(pools), pool_key), flush=True)
            cap = resolver.resolve(pool_key)
            per_pool_capital.append(cap.as_config())
            print("  capital={:.6g} {}  gas={:.6g} {}".format(
                cap.initial_capital, cap.numeraire, cap.rebalance_gas_cost, cap.numeraire), flush=True)
            rows = analyse_pool(
                pool_key, start=args.start, end=args.end, data_dir=data_dir,
                granularity=args.granularity, frequency=args.frequency, quick=args.quick,
                initial_capital=cap.initial_capital,
                rebalance_gas_cost=cap.rebalance_gas_cost,
            )
            all_rows.extend(rows)
            widths_by_label = {}
            for row in rows:
                widths_by_label.setdefault(row.label, []).append(row.optimal_width)
            summary = "  ".join(
                "{}:w~{:.3f}(n={})".format(label, mean(widths), len(widths))
                for label, widths in sorted(widths_by_label.items())
            )
            sig = pool_significance(rows)[0]
            print("  optimal width by regime -> {}".format(summary), flush=True)
            print("    width~regime perm p={:.3f}  width~log(RV) r={:+.2f} (p={:.3f})  "
                  "PL~div r={:+.2f} (p={:.3f}, partial|RV={:+.2f})".format(
                      sig["width_regime_perm_p"], sig["width_logrv_corr"],
                      sig["width_logrv_corr_p"], sig["pl_div_corr"],
                      sig["pl_div_corr_p"], sig["pl_div_partial_corr_given_rv"]), flush=True)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    config = {
        "pools": list(pools), "data_dir": str(data_dir), "granularity": args.granularity,
        "start": args.start, "end": args.end, "frequency": args.frequency, "quick": args.quick,
        "capital_usd": args.capital_usd, "gas_frac": args.gas_frac,
        "capital_override": args.capital, "gas_override": args.rebalance_gas_cost,
        "per_pool_capital": per_pool_capital,
    }
    write_outputs(all_rows, output_dir, config)
    print("\nsaved artifacts: {}".format(output_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
