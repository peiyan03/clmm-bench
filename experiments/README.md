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

## The study: one command

`run_study.py` is the single entry point. It runs every diagnostic across all pools and
writes the full bundle in one call. All the computation lives in
`clmm_bench.analysis.evaluation.study_runner`, so this file (and a notebook) only
orchestrate:

```bash
# full study into one bundle, with live progress
python experiments/run_study.py --output-dir experiments/results/final

# gas sensitivity / stress sweep; assembles SUMMARY_diagnostics_vs_gas.csv in code
python experiments/run_study.py --gas-sweep 0,0.0005,0.001,0.0025 \
    --output-dir experiments/results/final_gas_sweep
```

Diagnostics are selectable with `--diagnostics` (comma list from
`evaluation,ranking,pbo,dsr,regime`; default all five).

From a Jupyter notebook (the only interaction is with the package):

```python
from clmm_bench.analysis.evaluation.study_runner import run_study, run_sweep, build_diagnostics_vs_gas
res = run_study(quick=True, progress=print)   # live logging
res.to_frames()["dsr"]                          # DataFrames for exploration
res.write("experiments/results/my_run")         # persist the CSV/JSON/MD bundle
```

Then freeze the figures from the bundle (needs the `plot` extra):

```bash
python experiments/make_figures.py --results-dir experiments/results/final
```

**Transaction-cost sensitivity:** the study accepts `--rebalance-cost-pct` (swap,
default 0.0005) and `--rebalance-gas-cost` (fixed gas per rebalance, token1 units,
default 0.0). Use `--gas-sweep` for the sensitivity check.

## Quick / simple runs

```bash
python experiments/run_study.py --quick --pool usdc_weth_005   # fast smoke of the pipeline
python experiments/run_historical.py                           # passive-vs-reset table, one pool
```

## Runners

| Runner | What it does | Key output |
|--------|--------------|------------|
| `run_study.py` | The whole study: grid + walk-forward OOS, ranking stability, PBO, DSR, regime PL | full bundle (CSV/JSON/MD) |
| `make_figures.py` | Renders the six Chapter-5 figures from a bundle's CSVs | `figures/*.png` |
| `run_historical.py` | Passive-vs-reset comparison over one pool (auxiliary, not part of the study) | stdout table |

## Result bundles

`experiments/results/` is git-ignored. Live bundles:

| Bundle | Status |
|--------|--------|
| `final/` | **Canonical** — the Chapter-5 tables and figures come from here |
| `final_gas_sweep/` | **Canonical** — gas sensitivity (4 levels: 0, 0.0005, 0.001, 0.0025) |
| `dump/` | Superseded; do **not** cite numbers from these |

## `dump/`

`experiments/dump/` holds the per-runner CLIs that `run_study.py` superseded
(`run_evaluation.py`, `analyze_results.py`, `run_pbo.py`, `run_dsr.py`,
`run_regime_pl.py`). They are thin wrappers over the *same* library functions the study
calls, so their output is byte-comparable — they are kept only because
`tests/experiments/` still exercises the underlying functions through them, and
`study_runner.py` has no direct test coverage yet. Do not add new work here.
