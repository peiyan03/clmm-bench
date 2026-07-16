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
import csv
import importlib.util
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Sequence

from clmm_bench.data.pools import POOL_REGISTRY
from clmm_bench.metrics import deflated_sharpe_ratio, per_observation_sharpe
from clmm_bench.metrics.deflated_sharpe import (
    DSRResult,
    _variance,
    expected_max_sharpe,
    return_moments,
)

# Reuse the PBO runner's data-loading + daily matrix rather than duplicate it.
_RUN_PBO_PATH = Path(__file__).resolve().parent / "run_pbo.py"
_SPEC = importlib.util.spec_from_file_location("run_pbo", _RUN_PBO_PATH)
run_pbo = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_pbo)

DAYS_PER_YEAR = 365.0
MAIN_STUDY_POOLS = run_pbo.MAIN_STUDY_POOLS
DEFAULT_START = run_pbo.DEFAULT_START
DEFAULT_END = run_pbo.DEFAULT_END
RESULTS_DIR = run_pbo.REPOSITORY_ROOT / "experiments" / "results" / "dsr"


@dataclass(frozen=True)
class PoolDSR:
    """Deflated-Sharpe outcome for one pool's grid winner.

    The winner is the maximum-Sharpe config (the quantity DSR deflates), which may
    differ from the maximum-return config the walk-forward selects on; both names
    are recorded. ``result`` is the DSR at the nominal ``N`` trials;
    ``dsr_effective_n`` re-computes it at an *effective* trial count that discounts
    the strong collinearity of the 30 shared-price-path configs.
    """

    pool_key: str
    selected_config: str
    return_winner_config: str
    total_return: float
    effective_n: float
    dsr_effective_n: float
    lag1_autocorr: float
    result: DSRResult


def _cumulative_return(daily: Sequence[float]) -> float:
    """Compound daily returns into a total return (equals total_return)."""
    growth = 1.0
    for r in daily:
        growth *= 1.0 + r
    return growth - 1.0


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) ** 0.5


def effective_n(series: Sequence[Sequence[float]]) -> float:
    """Effective independent trial count from the configs' mean pairwise correlation.

    ``N_eff = 1 + (N-1)(1 - rho_bar)`` clamped to ``[1, N]``. Highly collinear
    grids (rho_bar -> 1) collapse to ~1 effective trial; independent ones keep N.
    """
    n = len(series)
    if n < 2:
        return float(n)
    corrs = [
        _pearson(series[i], series[j])
        for i in range(n) for j in range(i + 1, n)
    ]
    rho_bar = max(0.0, sum(corrs) / len(corrs)) if corrs else 0.0
    return max(1.0, min(float(n), 1.0 + (n - 1) * (1.0 - rho_bar)))


def lag1_autocorrelation(returns: Sequence[float]) -> float:
    """Lag-1 autocorrelation of a return series (0 if undefined)."""
    n = len(returns)
    if n < 3:
        return 0.0
    mean = sum(returns) / n
    denom = sum((r - mean) ** 2 for r in returns)
    if denom == 0.0:
        return 0.0
    num = sum((returns[i] - mean) * (returns[i - 1] - mean) for i in range(1, n))
    return num / denom


def run_pool_dsr(
    pool_key: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    data_dir: Optional[Path] = None,
    granularity: str = "hour",
    quick: bool = False,
) -> PoolDSR:
    """Compute the Deflated Sharpe Ratio for one pool's max-Sharpe config."""
    matrix, names = run_pbo.daily_return_matrix(
        pool_key, start=start, end=end, data_dir=data_dir,
        granularity=granularity, quick=quick,
    )
    n_configs = len(names)
    series = [[matrix[t][n] for t in range(len(matrix))] for n in range(n_configs)]
    trial_sharpes = [per_observation_sharpe(s) for s in series]
    cumulative = [_cumulative_return(s) for s in series]

    # Deflate the metric that was optimised over: the maximum Sharpe (Bailey).
    selected = max(range(n_configs), key=lambda n: trial_sharpes[n])
    return_winner = max(range(n_configs), key=lambda n: cumulative[n])
    n_eff = effective_n(series)
    result = deflated_sharpe_ratio(series[selected], trial_sharpes)
    # The expected-max bar needs >= 2 trials; below that the correction is
    # negligible anyway, so clamp for the formula while reporting the true N_eff.
    result_eff = deflated_sharpe_ratio(series[selected], trial_sharpes, n_trials=max(2.0, n_eff))
    return PoolDSR(
        pool_key=pool_key,
        selected_config=names[selected],
        return_winner_config=names[return_winner],
        total_return=cumulative[selected],
        effective_n=n_eff,
        dsr_effective_n=result_eff.dsr,
        lag1_autocorr=lag1_autocorrelation(series[selected]),
        result=result,
    )


def write_outputs(rows: Sequence[PoolDSR], output_dir: Path, config: dict) -> None:
    """Persist dsr.csv (one row per pool)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dsr_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    fieldnames = [
        "pool", "sharpe_winner_config", "return_winner_config", "total_return",
        "n_obs", "n_trials", "effective_n",
        "sharpe_daily", "sharpe_annual_naive", "lag1_autocorr",
        "expected_max_sharpe_daily", "deflated_sharpe_ratio",
        "deflated_sharpe_ratio_effective_n", "skew", "kurtosis",
    ]
    with (output_dir / "dsr.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            dsr = row.result
            writer.writerow({
                "pool": row.pool_key,
                "sharpe_winner_config": row.selected_config,
                "return_winner_config": row.return_winner_config,
                "total_return": row.total_return,
                "n_obs": dsr.n_obs,
                "n_trials": dsr.n_trials,
                "effective_n": row.effective_n,
                "sharpe_daily": dsr.sharpe,
                "sharpe_annual_naive": dsr.sharpe * math.sqrt(DAYS_PER_YEAR),
                "lag1_autocorr": row.lag1_autocorr,
                "expected_max_sharpe_daily": dsr.expected_max_sharpe,
                "deflated_sharpe_ratio": dsr.dsr,
                "deflated_sharpe_ratio_effective_n": row.dsr_effective_n,
                "skew": dsr.skew,
                "kurtosis": dsr.kurtosis,
            })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", action="append", choices=sorted(POOL_REGISTRY),
                        help="pool key; repeatable (default: 5 main pools)")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--granularity", default="hour", choices=["hour", "day"])
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pools = tuple(args.pool) if args.pool else MAIN_STUDY_POOLS
    data_dir = args.data_dir or run_pbo.default_data_dir()
    output_dir = args.output_dir or (RESULTS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

    print("CLMM-Bench Deflated Sharpe Ratio", flush=True)
    print("results: {}\npools: {}\n".format(output_dir, len(pools)), flush=True)

    rows: List[PoolDSR] = []
    try:
        for index, pool_key in enumerate(pools, start=1):
            print("[{}/{}] {} ...".format(index, len(pools), pool_key), flush=True)
            row = run_pool_dsr(
                pool_key, start=args.start, end=args.end,
                data_dir=data_dir, granularity=args.granularity, quick=args.quick,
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
