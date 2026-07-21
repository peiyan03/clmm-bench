# Analysis layer

Turns simulation runs into results. This is where the dissertation's contribution lives:
the strategies below it are the literature's, but the question of *whether selecting among
them works* is asked here.

Nothing in this layer prints, plots on import, or writes files as a side effect. Drivers
accept an optional `progress` callable and route messages through it; the caller decides
whether that is `print`, a notebook widget, or nothing at all.

```
analysis/
├── metrics/       Pure statistics -- no pools, no files, no I/O
├── evaluation/    The study -- what is searched, how it is run, what is reported
└── reporting/     Serialization -- bundles, tables, plots
```

## The dependency rule

`metrics` ← `evaluation` ← `reporting`. Metrics never import evaluation; evaluation never
imports reporting. `reporting` is the only layer that touches the filesystem, apart from
the data reads the diagnostics perform.

## `metrics/` — pure statistics

Functions of a recorded run, or of a return series. No pool keys, no paths.

| Module | Contents |
|---|---|
| `returns.py`, `risk.py` | total return, volatility, Sharpe, Sortino, max drawdown |
| `il.py`, `decomposition.py` | impermanent loss, P&L attribution |
| `activity.py` | capital efficiency, time in range, rebalance counts and costs |
| `deflated_sharpe.py` | Deflated Sharpe Ratio, expected maximum Sharpe, effective trials |
| `cscv.py` | Probability of Backtest Overfitting via CSCV |
| `predictable_loss.py` | Predictable Loss and realised variance |
| `stats.py` | Spearman, Pearson, partial correlation, ranks, compounding |
| `settings.py` | annualisation from a dataset name |

**One trap.** `cscv._sharpe` divides by the *sample* standard deviation;
`metrics.per_observation_sharpe` divides by the *population* one. They look like
duplicates and are not — substituting one for the other shifts every reported PBO value.
The code says so at the definition.

## `evaluation/` — the study

Three readable layers:

**`runner.py` — the single entry point.** `run_study` runs any subset of the diagnostics
over any set of pools in one call; `run_sweep` repeats that across a gas ladder;
`build_diagnostics_vs_gas` assembles the cross-diagnostic summary. The CLI
(`experiments/run_study.py`) and the notebook workflow are both thin skins over it.

**`diagnostics/` — one module per reported diagnostic.** Each owns its artifacts in the
output bundle, and the module names are the selectable keys in `ALL_DIAGNOSTICS`:

| Module | Produces |
|---|---|
| `pool_evaluation.py` | full-sample grid + walk-forward folds → `cross_pool_summary.csv`, `fold_*.csv` |
| `ranking.py` | Spearman train/test rank stability → `ranking_stability.csv` |
| `pbo.py` | Probability of Backtest Overfitting → `pbo.csv` |
| `dsr.py` | Deflated Sharpe Ratio of the grid winner → `dsr.csv` |
| `regime.py` | regime-conditioned optimal width, Predictable Loss → `regime_pl.csv` |
| `passive_baselines.py` | passive positions at each grid width → `passive_baselines.csv`, `passive_baselines.md` |

**Two controls, do not conflate them.** `pool_evaluation.py` reports a *fixed reference*
(`fixed_reference_gap` and friends) — the untuned config `reset_w0.100_exit`, which is a
member of the searched grid, so the gap measures the value of the parameter search alone.
`passive_baselines.py` reports a *passive baseline* — a different strategy family, kept out
of the searched grid, measuring whether rebalancing was worth doing at all. `reset_w0.100_exit`
still rebalances on every range exit; it is not passive.

**The shared vocabulary** the diagnostics are built from: `scope.py` (which pools and
window), `capital.py` (USD → per-pool token1 capital and gas), `grid.py` (the searched
configurations), `comparison.py` and `selection.py` (running and scoring), `walk_forward.py`
(the train/test schedule), `regimes.py` (regime labels).

### The rule that protects the reported numbers

**The searched grid is 40 reset configurations. Passive is reported, never selected.**

`default_reset_grid()` returns 8 widths × 5 threshold fractions. `passive_baseline_grid()`
is deliberately *not* part of it. Adding anything to the searched grid changes the trial
count, and the trial count is an input to PBO, to the Deflated Sharpe Ratio's null, to rank
stability and to the oracle-match chance baseline — so it would move every reported figure
at once. There is a test asserting the grid is still 40 and contains no `passive_` entry;
if you are changing the grid on purpose, that test is the thing to read first.

The threshold is expressed as a *fraction* of the exit distance `w/(1+w)` rather than as an
absolute price move, so the same fraction means the same thing at every width and no
configuration silently duplicates its never-rebalancing twin.

## `reporting/` — serialization

`bundle.py` writes every CSV, JSON and Markdown artifact; `tables.py` renders the readable
metric panel; `plots.py` holds the six figures behind the optional `[plot]` extra.

**Convention worth preserving:** CSVs are written with the `csv` module, never
`DataFrame.to_csv`. Bundles are compared byte for byte between runs to prove a refactor
changed no result, and the two writers do not produce identical bytes.

## Tests

`tests/metrics/`, `tests/evaluation/`, `tests/reporting/`. The evaluation tests assert
behaviour rather than smoke — that a passive position never rebalances and is therefore
immune to gas, that a wider range holds longer, that concentration pays only while in
range, and that the searched grid has not grown.
