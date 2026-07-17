# Experiments

Runnable studies that drive the `clmm_bench` framework. These are **entry points**,
not library code: each imports the installed package (`pip install -e .`) and reads
the cleaned Parquet under `data/clean/` (falling back to `data/`). `experiments/` is
**not** a package — run each script directly:

```bash
python experiments/<runner>.py [options]
```

Shared study scope (pools + window) and the reset grid live in the library
(`clmm_bench.analysis.evaluation`), so every runner searches the same sweep over the
same five pools and window by default. Override per run with `--pool`, `--start`,
`--end`, etc.

## The study bundle (Chapter 5)

The audit runners all write into one shared bundle directory. Run them in this order
into `experiments/results/full_window`:

```bash
# 1. Main runner: full-sample grid + walk-forward OOS, per pool
python experiments/run_evaluation.py  --output-dir experiments/results/full_window

# 2. Ranking stability (post-processes the evaluation bundle; needs fold_grid_results.csv)
python experiments/analyze_results.py --results-dir experiments/results/full_window

# 3-5. The three overfitting diagnostics (each appends to the bundle)
python experiments/run_pbo.py         --output-dir experiments/results/full_window   # E3 PBO / CSCV
python experiments/run_dsr.py         --output-dir experiments/results/full_window   # E6 Deflated Sharpe
python experiments/run_regime_pl.py   --output-dir experiments/results/full_window   # E7 Predictable Loss

# 6. Freeze the six figures (needs the plot extra; reads the CSVs above)
python experiments/make_figures.py    --results-dir experiments/results/full_window
```

**Transaction-cost sensitivity:** `run_evaluation.py` accepts `--rebalance-cost-pct`
(swap, default 0.0005) and `--rebalance-gas-cost` (fixed gas per rebalance, token1
units, default 0.0). Sweep the gas value (e.g. `0`, `5`, `10`, `25` on the USDC pools)
for the sensitivity check.

## Quick / simple runs

```bash
python experiments/run_evaluation.py --quick --pool usdc_weth_005   # fast smoke of the pipeline
python experiments/run_historical.py                               # passive-vs-reset table, one pool
```

Omit `--output-dir` on a runner and it writes to a timestamped subfolder under
`experiments/results/<runner>/`.

## Runners

| Runner | What it does | Key output |
|--------|--------------|------------|
| `run_evaluation.py` | Grid + walk-forward OOS over all study pools (the main runner) | `cross_pool_summary.csv`, `fold_grid_results.csv` |
| `analyze_results.py` | Spearman train/test ranking stability from an evaluation bundle | `ranking_stability.csv` |
| `run_pbo.py` | E3 — Probability of Backtest Overfitting via CSCV | `pbo.csv` |
| `run_dsr.py` | E6 — Deflated Sharpe Ratio of each pool's grid winner | `dsr.csv` |
| `run_regime_pl.py` | E7 — regime-conditioned optimal width + Predictable Loss | `regime_pl.csv`, `regime_summary.csv` |
| `make_figures.py` | Renders the six Chapter-5 figures from the CSVs above | `figures/*.png` |
| `run_historical.py` | Simple passive-vs-reset comparison over one pool | stdout table |

`experiments/results/` is git-ignored; `full_window/` is the live study bundle.
