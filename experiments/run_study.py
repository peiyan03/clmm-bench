"""One-shot study driver: the whole audit in a single command (or notebook call).

Runs the requested diagnostics across all study pools at one capital/gas setting,
or sweeps a gas ratio ladder (the sensitivity / stress axis) and assembles the
cross-diagnostic summary table. All computation lives in
``clmm_bench.analysis.evaluation.runner``; this file is only the CLI.

    # full study into one bundle, live progress
    python experiments/run_study.py --output-dir experiments/results/final

    # gas sensitivity sweep (retail<->institutional), summary table assembled in code
    python experiments/run_study.py --gas-sweep 0,0.0005,0.001,0.0025 \
        --output-dir experiments/results/final_gas_sweep

From a notebook::

    from clmm_bench.analysis.evaluation import run_study
    res = run_study(quick=True, progress=print)
    res.to_frames()["dsr"]
"""

import argparse
from pathlib import Path

from clmm_bench.analysis.evaluation import (
    ALL_DIAGNOSTICS,
    MAIN_STUDY_POOLS,
    STUDY_END,
    STUDY_START,
    build_diagnostics_vs_gas,
    run_study,
    run_sweep,
)
from clmm_bench.data.pools import POOL_REGISTRY


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY),
                        help="pool key; repeatable (default: 5 main pools)")
    parser.add_argument("--diagnostics", default=",".join(ALL_DIAGNOSTICS),
                        help="comma list from evaluation,ranking,pbo,dsr,regime")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--granularity", default="hour", choices=["hour", "day"])
    parser.add_argument("--start", default=STUDY_START)
    parser.add_argument("--end", default=STUDY_END)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--capital-usd", type=float, default=10_000.0)
    parser.add_argument("--gas-frac", type=float, default=0.0,
                        help="single gas/capital ratio (ignored if --gas-sweep given)")
    parser.add_argument("--gas-sweep", type=str, default=None,
                        help="comma list of gas ratios, e.g. 0,0.0005,0.001,0.0025")
    parser.add_argument("--rebalance-cost-pct", type=float, default=0.0005,
                        help="swap cost charged per rebalance, as a fraction of principal")
    parser.add_argument("--capital", type=float, default=None,
                        help="token1-unit capital override; bypasses --capital-usd "
                             "resolution and is applied verbatim to every pool "
                             "(reproduces pre-capital-fix bundles)")
    parser.add_argument("--rebalance-gas-cost", type=float, default=None,
                        help="token1-unit gas override; bypasses --gas-frac resolution "
                             "and is applied verbatim to every pool")
    parser.add_argument("--n-splits", type=int, default=16)
    parser.add_argument("--frequency", default="month", choices=["month", "quarter"])
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pools = tuple(args.pool) if args.pool else MAIN_STUDY_POOLS
    diagnostics = tuple(d.strip() for d in args.diagnostics.split(",") if d.strip())
    common = dict(
        pools=pools, diagnostics=diagnostics, data_dir=args.data_dir,
        start=args.start, end=args.end, granularity=args.granularity, quick=args.quick,
        capital_usd=args.capital_usd, capital=args.capital,
        rebalance_gas_cost=args.rebalance_gas_cost,
        rebalance_cost_pct=args.rebalance_cost_pct,
        n_splits=args.n_splits, frequency=args.frequency,
        progress=lambda msg: print(msg, flush=True),
    )

    if args.gas_sweep:
        gas_fracs = [float(g) for g in args.gas_sweep.split(",")]
        results = run_sweep(gas_fracs, **common)
        for gas, res in results.items():
            sub = args.output_dir / "gas_{}".format(str(gas).replace(".", "p"))
            res.write(sub)
            print("saved {}".format(sub), flush=True)
        table = build_diagnostics_vs_gas(results)
        summary_path = args.output_dir / "SUMMARY_diagnostics_vs_gas.csv"
        table.to_csv(summary_path, index=False)
        print("\nsaved summary table: {}".format(summary_path), flush=True)
        print(table.to_string(index=False))
    else:
        res = run_study(gas_frac=args.gas_frac, **common)
        res.write(args.output_dir)
        print("\nsaved bundle: {}".format(args.output_dir), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
