# Experiments

Runnable entry points that drive the `clmm_bench` framework. These are **not** library
code and `experiments/` is **not** a package: each script imports the installed package
(`pip install -e .`) and reads cleaned Parquet from `data/clean/`, falling back to `data/`.

```bash
python experiments/<runner>.py [options]
```

All computation lives in `clmm_bench.analysis.evaluation.runner`; these files only
orchestrate. Shared study scope (pools + window) and the searched grid live in the library
too, so every run searches the same sweep over the same five pools by default. Override
per run with `--pool`, `--start`, `--end`.

| Runner | What it does | Key output |
|--------|--------------|------------|
| `run_study.py` | The whole study: grid + walk-forward OOS, rank stability, PBO, DSR, regime/PL, passive baselines | full bundle (CSV/JSON/MD) |
| `make_figures.py` | Renders the six Chapter-5 figures from a bundle's CSVs | `figures/*.png` |

---

# The runbook

Run everything from the repository root. Steps 1–2 take seconds; **steps 4–5 are slow** —
five pools × 40 configurations × 27 walk-forward folds, and step 5 repeats all of that
four times. Prefix with `caffeinate -i` on macOS so the machine does not sleep mid-run.

## ⚠️ Before you start

**Never write into `experiments/results/final/` or `final_gas_sweep/`.** Those are the
canonical bundles the dissertation's numbers come from. Always write to a new directory
and diff (step 6), then promote only if it matches.

## 1. Tests

```bash
.venv/bin/python -m pytest -q
```

## 2. Smoke test — is the pipeline alive?

One pool, reduced grid. Finishes in seconds and exercises every diagnostic.

```bash
.venv/bin/python experiments/run_study.py --quick --pool usdc_weth_005 \
    --output-dir /tmp/smoke
```

## 3. Passive baselines only — the fastest useful output

No grid search, so it returns quickly. `passive_baselines.md` is a readable table of the
narrow-vs-wide trade-off.

```bash
.venv/bin/python experiments/run_study.py --pool usdc_weth_005 \
    --diagnostics passive_baselines --output-dir /tmp/baselines
cat /tmp/baselines/passive_baselines.md
```

## 4. The full study — all pools, all diagnostics

`--diagnostics` defaults to all six, so this runs everything including passive baselines.

```bash
caffeinate -i .venv/bin/python experiments/run_study.py \
    --output-dir experiments/results/final
```

## 5. The transaction-cost ladder — retail to institutional

Runs the whole study once per gas level and assembles
`SUMMARY_diagnostics_vs_gas.csv` in code.5

```bash
caffeinate -i .venv/bin/python experiments/run_study.py \
    --gas-sweep 0,0.0005,0.001,0.0025 \
    --output-dir experiments/results/final_gas_sweep
```

## 6. Verify nothing moved

`passive_baselines.*` is new, so exclude it; everything else must be byte-identical to the
canonical bundle.

```bash
diff -r --exclude=config.json --exclude='passive_baselines.*' --exclude=figures \
    experiments/results/final experiments/results/final_v2 \
  && echo "✅ IDENTICAL — reported numbers unchanged, safe to promote"
```

> **Bundles generated before the control rename will not diff clean**, because the column
> and file names changed (`baseline_*` → `fixed_reference_*`, `baselines.*` →
> `passive_baselines.*`). No number changed — the rename was verified to produce
> byte-identical output once the names are mapped. To diff against a pre-rename bundle,
> normalise the old one first:
>
> ```bash
> sed -e 's/avg_baseline_return/avg_fixed_reference_return/g' \
>     -e 's/avg_baseline_gap/avg_fixed_reference_gap/g' \
>     -e 's/baseline_underperformance_count/fixed_reference_underperformance_count/g' \
>     -e 's/selected_underperforms_baseline/selected_underperforms_fixed_reference/g' \
>     -e 's/baseline_test_return/fixed_reference_test_return/g' \
>     -e 's/baseline_gap/fixed_reference_gap/g' \
>     -e 's/baseline_losses/fixed_ref_losses/g' OLD.csv > OLD_normalised.csv
> ```

## 7. Promote (only if step 6 printed ✅)

```bash
mv experiments/results/final experiments/results/dump/final_prebaselines
mv experiments/results/final_v2 experiments/results/final
```

## 8. Figures

Needs the `plot` extra (`pip install -e ".[plot]"`).

```bash
.venv/bin/python experiments/make_figures.py \
    --results-dir experiments/results/final
```

---

# Options

## Selecting diagnostics

`--diagnostics` takes a comma list; the default is all six.

| Key | Produces |
|---|---|
| `evaluation` | full-sample grid + walk-forward folds → `cross_pool_summary.csv`, `fold_*.csv` |
| `ranking` | Spearman train/test rank stability → `ranking_stability.csv` |
| `pbo` | Probability of Backtest Overfitting → `pbo.csv` |
| `dsr` | Deflated Sharpe Ratio → `dsr.csv` |
| `regime` | regime-conditioned width + Predictable Loss → `regime_pl.csv` |
| `passive_baselines` | passive at each grid width → `passive_baselines.csv`, `passive_baselines.md` |

```bash
--diagnostics evaluation,ranking     # walk-forward and rank stability only
--diagnostics pbo,dsr                # the two overfitting statistics
--diagnostics passive_baselines      # passive only, no grid search
```

`ranking` is derived from the walk-forward fold grids, so requesting it alone still runs
`evaluation`.

**`passive_baselines` cannot move any selection statistic.** Passive is reported *alongside* the
searched grid, never as a candidate within it — the grid stays at exactly 40 reset
configurations, which is what keeps PBO, DSR, rank stability and the oracle-match chance
comparable across runs.

### Two controls, two different questions

The bundle carries two separate controls. They are named differently on purpose, because
they answer different questions and can point opposite ways.

| | **fixed reference** | **passive baseline** |
|---|---|---|
| Columns / files | `fixed_reference_test_return`, `fixed_reference_gap`, `selected_underperforms_fixed_reference` in `fold_summary.csv`; `avg_fixed_reference_*` in `cross_pool_summary.csv` | `passive_baselines.csv`, `passive_baselines.md` |
| What it is | the single config `reset_w0.100_exit` | `passive_w0.020` … `passive_w0.500` |
| Strategy family | reset — **inside** the searched grid | passive — **outside** it, by design |
| Answers | did *tuning the reset parameters* beat leaving them untuned? | did *rebalancing at all* beat never touching the position? |
| Set by | `_fixed_reference_config()` in `pool_evaluation.py` | `passive_baseline_grid()` in `grid.py` |

Note that `reset_w0.100_exit` is **not** a passive strategy: `_exit` means it re-centres
only once price leaves the range, which on the volatile pools is still north of a hundred
rebalances over the window. Report both controls, or neither.

## Pools and window

```bash
--pool usdc_weth_005 --pool wbtc_weth_005    # repeatable; default is all five
--start 2023-07-01 --end 2026-06-01          # UTC, end exclusive
--granularity hour                           # or day
--quick                                      # reduced grid, for smoke runs
```

## Capital and costs

Capital is given in USD and resolved per pool into token1 units through a recorded
numeraire price, so $10,000 means the same thing on a USDC pool and a WETH pool. Both
resolved values are written to the bundle's `config.json`.

```bash
--capital-usd 10000        # USD target (default)
--gas-frac 0.001           # fixed gas per rebalance, as a fraction of capital
--gas-sweep 0,0.0005,0.001,0.0025   # ladder; overrides --gas-frac
--rebalance-cost-pct 0.0005         # swap cost as a fraction of principal
```

`--capital` and `--rebalance-gas-cost` remain as raw **token1** overrides for reproducing
pre-fix bundles exactly. Prefer the USD flags for anything new.

---

# From a notebook

The only interaction is with the package — no scripts involved.

```python
from clmm_bench.analysis.evaluation import run_study, run_sweep, build_diagnostics_vs_gas

res = run_study(quick=True, progress=print)      # live logging
res.to_frames()["passive_baselines"]                     # DataFrames for exploration
res.write("experiments/results/my_run")          # persist the bundle

ladder = run_sweep([0, 0.0005, 0.001, 0.0025], progress=print)
build_diagnostics_vs_gas(ladder)                 # the cross-diagnostic summary table
```

---

# Result bundles

`experiments/results/` is git-ignored.

| Bundle | Status |
|--------|--------|
| `final/` | **Canonical** — the Chapter-5 tables and figures come from here |
| `final_gas_sweep/` | **Canonical** — gas sensitivity at 0, 0.0005, 0.001, 0.0025 |
| `dump/` | Superseded; do **not** cite numbers from these |

Every bundle records the parameters that produced it in `config.json`, including the
resolved per-pool capital and gas. Re-running the same command on the same data reproduces
the bundle byte for byte.

---

# What used to be here

The per-diagnostic CLIs (`run_evaluation.py`, `analyze_results.py`, `run_pbo.py`,
`run_dsr.py`, `run_regime_pl.py`) and the standalone passive-vs-reset script
(`run_historical.py`) have all been folded into `run_study.py`. They were thin wrappers
over the same library functions the study calls, so nothing they could produce is lost —
the passive panel `run_historical.py` printed is now `passive_baselines.csv` / `passive_baselines.md`, for
every pool and gas level rather than one pool. Recover them from git history if a bundle
ever needs regenerating one diagnostic at a time.

See also: [analysis layer](../src/clmm_bench/analysis/README.md) ·
[data layer](../src/clmm_bench/data/README.md) ·
[project README](../README.md)
