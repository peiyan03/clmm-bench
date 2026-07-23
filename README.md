# CLMM-Bench

**Benchmarking Liquidity Provision Strategies in Uniswap v3 — An Out-of-Sample Audit of
Parameter Selection**

A modular, reproducible framework for evaluating concentrated-liquidity provision (LP)
strategies in Uniswap v3-style Concentrated Liquidity Market Makers (CLMMs), and an
out-of-sample audit of whether the parameter choices such a framework produces actually
survive contact with new data.

> MSc Computational Finance dissertation, King's College London (module 7CCSMPRJ).
> Author: **Peiyan Zou** · Supervisor: **Dr Stefanos Leonardos**.

<!-- TODO(Peiyan): add badges once the repo is public, e.g. license, DOI, Python version -->

## Links

| | |
|---|---|
| Dissertation (PDF) | <!-- TODO(Peiyan): link the submitted PDF or a release asset --> |
| Preprint / paper | <!-- TODO(Peiyan): arXiv or SSRN link, if you publish the paper track --> |
| Archived code + data (DOI) | <!-- TODO(Peiyan): Zenodo DOI if you archive for submission --> |
| Data source | [Dune Analytics](https://dune.com) query `7981577` (see [`data/clients/`](src/clmm_bench/data/clients/README.md)) |

---

## Abstract

<!-- TODO(Peiyan): paste the final abstract from the dissertation here, or a 150-word
     version of it. Keep it in sync with structure/abstract.tex. -->

## Motivation

The framework is the *instrument*, not the finding. It exists to answer a question about
method rather than to propose a profitable strategy:

> If you search a grid of LP configurations, pick the best one in-sample, and deploy it —
> does that choice hold up out-of-sample? And do the standard diagnostics for detecting
> backtest overfitting agree with each other when you do?

Three layers, and the contribution is the upper two:

1. **Strategies** — passive and reset-based LP over real pool history. Taken from the
   literature; not novel.
2. **Selection audit** — walk-forward: choose in-sample, measure out-of-sample, and
   compare against both a naive default and a hindsight oracle.
3. **Diagnostic reliability** — whether the Probability of Backtest Overfitting (PBO), the
   Deflated Sharpe Ratio (DSR) and rank stability tell a consistent story once realistic
   transaction costs are applied.

## Key findings

Numbers below are from [`experiments/results/final_gas_sweep/SUMMARY_diagnostics_vs_gas.csv`](experiments/README.md)
and are reproducible with the commands in [Reproducing the results](#reproducing-the-results).

**1. The borrowed overfitting diagnostics are artifacts of the cost model, and they
contradict each other.** Sweeping the gas cost from zero to 0.25% of capital on ETH/USDC
0.05%, holding everything else fixed:

| gas / capital | PBO | Spearman ρ | DSR | oracle gap |
|---|---|---|---|---|
| 0 | 0.4543 | 0.1230 | 0.5573 | −9.80% |
| 0.05% | 0.2565 | 0.6318 | 0.0011 | −8.04% |
| 0.10% | 0.1841 | 0.7331 | 2.91 × 10⁻⁵ | −8.10% |
| 0.25% | 0.1141 | 0.8369 | 1.13 × 10⁻⁶ | −8.07% |

PBO says overfitting fell ~4×. Rank stability says the ordering became ~7× more reliable.
DSR says the result collapsed from acceptable to essentially impossible. One knob, three
mutually inconsistent verdicts.

**Mechanism:** gas widens the spread between good and bad configurations. *Rank* statistics
read a wider spread as "the ordering is easy" and turn green; DSR's null scales with
cross-configuration Sharpe dispersion, so the same widening inflates the luck bar and turns
it red. Over this ladder the winner's daily Sharpe barely moves (0.0301 → 0.0281) while the
expected-maximum-under-luck bar rises ~6.7× (0.0257 → 0.1727). **DSR fails because of the
bar, not the strategy.**

**2. The oracle gap is stable, and it is the defensible number.** It sits near −8% across
the whole ladder. Because it compares the selected configuration against the best one *on
the same test window*, the regime is held fixed and the measurement cannot be dismissed as
market drift.

**3. Selection quality tracks pool volatility.** In-sample selection recovers the
out-of-sample winner well on calm pools and no better than chance on volatile ones
(27 folds, 40 configurations, so chance is Binomial(27, 1/40) with expectation 0.675):

| Pool | Oracle matches | Oracle gap |
|---|---|---|
| DAI/USDC 0.01% | 27 / 27 | 0.00% |
| wstETH/WETH 0.01% | 7 / 27 | −0.13% |
| WBTC/WETH 0.05% | 4 / 27 | −4.05% |
| ETH/USDC 0.30% | 1 / 27 | −8.20% |
| ETH/USDC 0.05% | 0 / 27 | −9.80% |

Note that 0/27 is *indistinguishable from* chance rather than worse than it: under the null,
P(X = 0) ≈ 0.50, so zero matches is the single most likely outcome of guessing. The DAI/USDC
row is a degenerate near-null — a stable pair where every configuration performs almost
identically — and is reported as such rather than as a success.

<!-- TODO(Peiyan): if the paper track adds block-bootstrap confidence intervals, put them
     here — a referee will look for them before anything else. -->

## Quick start

Requires Python 3.11 or newer. Development and all reported results used CPython 3.14.2.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[data,dev]"

# Run the test suite
.venv/bin/python -m pytest

# A fast end-to-end smoke of the audit pipeline
.venv/bin/python experiments/run_study.py --quick --pool usdc_weth_005 --output-dir /tmp/smoke

# Just the passive baselines (the narrow-vs-wide trade-off, no grid search)
.venv/bin/python experiments/run_study.py --pool usdc_weth_005 \
    --diagnostics passive_baselines --output-dir /tmp/baselines
```

To reproduce the reported results exactly, install the pinned environment they were
generated on instead of the declared ranges:

```bash
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install -e . --no-deps
```

Every run writes a bundle of CSV/JSON/Markdown artifacts. `passive_baselines.md` shows the
trade-off the framework exists to measure — passive positions held over three years of
ETH/USDC 0.05%, at $10,000, never rebalanced:

```
| metric             | passive_w0.020 | passive_w0.100 | passive_w0.500 |
| ------------------ | -------------- | -------------- | -------------- |
| total_return       | 0.3169         | 0.3744         | 0.4809         |
| fee_income         | 3119.3212      | 3598.0765      | 4636.4718      |
| impermanent_loss   | -0.0129        | -0.0034        | -0.0009        |
| capital_efficiency | 0.3119         | 0.3598         | 0.4636         |
| time_in_range      | 0.0314         | 0.1805         | 0.5736         |
| rebalance_count    | 0              | 0              | 0              |
```

Concentrating into a ±2% band leaves it in range only 3% of the time, so it earns less in
total than a ±50% band despite being far more concentrated while active. That tension —
concentration against range exit — is what the reset strategies and the selection audit
are about.

The bundle reports **two distinct controls**, and they answer different questions:

- **passive baseline** (`passive_baselines.csv`) — never-rebalanced positions, a *different*
  strategy family held deliberately outside the searched grid. Answers: *was rebalancing at
  all worth it?*
- **fixed reference** (`fixed_reference_gap` in `fold_summary.csv`) — the untuned config
  `reset_w0.100_exit`, a *member* of the searched grid. Answers: *was tuning the reset
  parameters worth it?*

`reset_w0.100_exit` is not passive — `_exit` means it re-centres whenever price leaves the
range, which on volatile pools is over a hundred rebalances. See
[`experiments/README.md`](experiments/README.md#two-controls-two-different-questions).

## Reproducing the results

The whole study is one command. The eight-step runbook — including the safety diff and
every flag — is in **[`experiments/README.md`](experiments/README.md)**; the short version:

```bash
# 1. Tests
.venv/bin/python -m pytest -q

# 2. Smoke test: one pool, reduced grid, seconds
.venv/bin/python experiments/run_study.py --quick --pool usdc_weth_005 \
    --output-dir /tmp/smoke

# 3. The full study: all 5 pools, all 6 diagnostics (slow)
caffeinate -i .venv/bin/python experiments/run_study.py \
    --output-dir experiments/results/final_v2

# 4. The transaction-cost ladder, retail -> institutional (slower: the study, 4x)
caffeinate -i .venv/bin/python experiments/run_study.py \
    --gas-sweep 0,0.0005,0.001,0.0025 \
    --output-dir experiments/results/final_gas_sweep_v2

# 5. Figures (needs the [plot] extra)
.venv/bin/python experiments/make_figures.py --results-dir experiments/results/final
```

> ⚠️ **Write to a new directory, never into `experiments/results/final/`.** That bundle is
> what the dissertation's numbers cite. Regenerate alongside it, diff, and promote only on
> a match — [step 6 of the runbook](experiments/README.md#6-verify-nothing-moved) has the
> exact command.

**Determinism.** The synthetic generator and the regime permutation test are seeded,
capital is resolved to a recorded per-pool quantity, and every run writes its resolved
parameters to `config.json` inside its own bundle. Re-running the same command on the same
data reproduces the bundle byte for byte — which is how refactors are proved to have
changed no result.

## Data

Hourly OHLC, volume and liquidity per pool, pulled from Dune Analytics and cached as
Parquet. Five pools spanning three fee tiers and a volatility ladder, over
2023-07-01 → 2026-06-01:

| Pool | Fee tier | Role |
|---|---|---|
| DAI/USDC | 0.01% | stable/stable floor case |
| wstETH/WETH | 0.01% | correlated pair, near-pegged |
| WBTC/WETH | 0.05% | correlated pair, volatile |
| ETH/USDC | 0.05% | main study pool |
| ETH/USDC | 0.30% | fee-tier comparison |

Raw and cleaned data are kept separate, and the cleaning step (band filter plus a
thin-liquidity spike filter) is auditable and tested. `experiments/results/` and `data/`
are git-ignored — see [`src/clmm_bench/data/README.md`](src/clmm_bench/data/README.md) for
the fetch, clean and audit workflow.

<!-- TODO(Peiyan): decide whether to publish the cleaned Parquet files as a release asset
     or Zenodo archive so the results are reproducible without a Dune API key. -->

## Repository layout

The package is organised in three stages — **data** (input) → **system** (simulate) →
**analysis** (measure) — over a shared **core** kernel:

```
src/clmm_bench/          Importable framework package
├── __init__.py          Curated public API (stable re-exports)
├── core/                Shared kernel: domain objects + v3 math
│   ├── market.py        MarketState passed through the simulation
│   ├── pool.py          Static pool description
│   ├── position.py      Concentrated-liquidity position
│   └── v3_math.py       Uniswap v3 position mathematics
├── data/                Input: data sources + ingestion
│   ├── base.py          DataSource interface
│   ├── synthetic.py     Seeded synthetic GBM source (testing only)
│   ├── historical.py    HistoricalParquetSource (real on-chain replay)
│   ├── pools.py         PoolSpec registry (shared pool metadata)
│   ├── clean.py         Band + thin-liquidity spike filtering
│   ├── audit.py         Parquet integrity audit (clmm-check data)
│   └── clients/dune/    Dune fetch (clmm-fetch) + setup check (clmm-check dune)
├── system/              Simulate: the CLMM + strategies
│   ├── engine/          Event-driven engine (SimulationEngine, StepRecord) + fee model
│   └── strategies/      Strategy taxonomy (base, passive, reset)
└── analysis/            Measure: turn runs into results
    ├── metrics/         Pure statistics: metric panel, CSCV, deflated Sharpe
    ├── evaluation/      The study
    │   ├── runner.py    run_study / run_sweep -- the single entry point
    │   ├── diagnostics/ One module per reported diagnostic
    │   └── *.py         Scope, capital, grid, scoring, folds, regimes
    └── reporting/       Result bundles, tables and plots
experiments/             Thin CLIs over the package: the study and the figures
tests/                   Focused unit and replay tests
pyproject.toml           Package metadata, dependency groups, console scripts
docs/                    Preliminary project report
```

Each layer has its own README where the detail matters:
[`data/`](src/clmm_bench/data/README.md) ·
[`data/clients/`](src/clmm_bench/data/clients/README.md) ·
[`analysis/`](src/clmm_bench/analysis/README.md) ·
[`experiments/`](experiments/README.md)

## Design

The framework is built around **two extension points, both abstract base classes**, so it
can grow without rework:

- **`DataSource`** — where market data comes from. Synthetic GBM and historical Parquet
  sources implement the same interface.
- **`Strategy`** — where and when liquidity is placed. Strategies return only *price
  ranges*; the engine sizes the position from available capital and charges transaction
  costs. This keeps strategies small and pure, and makes the engine the single place that
  handles capital and accounting.

Everything else is plain functions and small data classes. Adding a strategy or data source
is one new class; adding a metric is one new pure function of the recorded history — the
engine is never touched.

### Price convention

Throughout the framework, `price` is the price of **token0 denominated in token1** (e.g.
for an ETH–USDC pool with token0 = ETH, `price` is the USDC price of one ETH). Position
values are reported in token1 units.

### Fee model (key modelling assumption)

In a backtest without tick-level data, fees earned by a position must be *modelled*. The
current model is a linear liquidity share, applied only while the position is in range:

```
fee_step = fee_tier × volume × (L / (active_liquidity + L))
```

`active_liquidity` means existing pool liquidity before adding the simulated position. If
unavailable, the position is assumed to capture the full `fee_tier × volume`. Eligibility
is all-or-none based on one representative price per bar; partial in-range time within a
bar is not modelled. This approximation is isolated in `engine.accrue_fee()`.

### Event timing

Each historical state is treated as a bar close. Fees from bar `t` accrue to the position
held during bar `t`; a rebalance decided from the closing state takes effect afterward.
This prevents a strategy from using a bar's close and then earning fees from that same
completed bar.

### Capital

Capital is specified in USD and resolved per pool into token1 units through a recorded
numeraire price, so a $10,000 position means the same thing on a USDC pool and a WETH pool.
Gas is expressed as a fraction of capital for the same reason. Both resolved values are
written into each bundle's `config.json`.

## Status and limitations

Complete for the dissertation: engine and v3 math, Dune ingestion and cleaning, the full
metric panel, walk-forward selection with oracle and fixed-reference comparisons, PBO, DSR,
rank stability, regime classification, Predictable Loss, the gas ladder, and passive
baselines — all reachable from one command.

Stated rather than hidden: hourly bars require an approximate fee model; ranges are not
snapped to initialisable ticks; the position's own price impact on rebalancing is not
simulated; gas is a swept fixed cost rather than time-varying gas data; and the strategy
family is deliberately narrow — this audits reset-parameter selection, not the universe of
LP policies.

Not planned: a YAML configuration layer was designed and dropped, because runs are
parameterised by CLI flags and each records its resolved parameters into `config.json`,
which is better provenance than a hand-edited spec — it records what actually ran.
Synthetic market regimes were dropped in favour of real on-chain data throughout.

## Scope

**In scope:** Uniswap v3-style LP simulation, event-driven backtesting on real on-chain
data, passive and reset strategies, common benchmarking metrics, and the out-of-sample
audit of parameter selection.

**Out of scope:** full blockchain/EVM simulation, smart-contract execution, tick-bitmap
replication, multi-agent ecosystems, reinforcement-learning agents, real-time execution.

## Citing this work

<!-- TODO(Peiyan): fill in once the dissertation is submitted and, if applicable, the
     paper is public. Replace the placeholders and delete this comment. -->

```bibtex
@mastersthesis{zou2026clmmbench,
  title  = {Benchmarking Liquidity Provision Strategies in Uniswap v3:
            An Out-of-Sample Audit of Parameter Selection},
  author = {Zou, Peiyan},
  school = {King's College London},
  year   = {2026},
  type   = {{MSc} dissertation},
  note   = {TODO: URL or DOI}
}
```

## License

<!-- TODO(Peiyan): choose a license and add the LICENSE file. MIT or Apache-2.0 is
     conventional for research code; check the KCL submission requirements first, since
     the dissertation itself may have separate terms. -->

## Acknowledgements

<!-- TODO(Peiyan): supervisor, anyone who reviewed the work, data providers. Keep this
     consistent with structure/acknowledgements.tex in the dissertation. -->
