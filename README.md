# CLMM-Bench

**A Benchmarking Framework for Liquidity Provision Strategies in Uniswap v3**

A modular, reproducible framework for evaluating concentrated-liquidity provision
(LP) strategies in Uniswap v3-style Concentrated Liquidity Market Makers (CLMMs).
It compares **passive**, **active**, and **reset-based** LP strategies under
common assumptions, market environments, and performance metrics.

> MSc Computational Finance project, King's College London (module 7CCSMPRJ).
> Author: **Peiyan Zou** · Supervisor: **Dr Stefanos Leonardos**.

---

## Status

🚧 **Research prototype.** A minimal end-to-end pipeline is in place and
verified on synthetic and historical data:

```
synthetic / historical data → simulation engine → strategy → v3 math → metrics
```

The simulation core uses the Python standard library only. Historical replay and
Dune ingestion use optional data dependencies. The current prototype reproduces
the core economic trade-off it is designed to study: narrow ranges earn more
fees per unit of capital but suffer larger impermanent loss.

## Quick start

Requires Python 3.9+. From the repository root, create an environment and install
the package in editable mode:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[data,dev]"

# Run tests and the synthetic smoke demo
.venv/bin/python -m pytest
.venv/bin/python experiments/run_skeleton.py

# Run the full-period historical baseline
.venv/bin/python experiments/run_historical.py
```

Example output:

```
CLMM-Bench skeleton  |  initial capital = 10,000 USDC

Passive (wide, width=0.5)
  total return    : +8.74%
  fee income      : 64.49 USDC
  principal vs HODL: -5.17%
  rebalance costs  : 0.00 USDC
  time in range   : 46.0%
  rebalances      : 0

Reset   (band, width=0.1)
  total return    : -7.43%
  fee income      : 584.93 USDC
  principal vs HODL: -26.05%
  rebalance costs  : 46.09 USDC
  time in range   : 98.2%
  rebalances      : 9
```

## Repository layout

The package is organised along the simulation pipeline
(**data → engine → strategy → metrics → evaluation → reporting**):

```
src/clmm_bench/          Importable framework package
├── __init__.py          Curated public API (stable re-exports)
├── check.py             clmm-check : project-wide pre-flight / audit dispatcher
├── core/                Domain objects + v3 math
│   ├── market.py        MarketState passed through the simulation
│   ├── pool.py          Static pool description
│   ├── position.py      Concentrated-liquidity position
│   └── v3_math.py       Uniswap v3 position mathematics
├── engine/              Event-driven simulation engine
│   ├── engine.py        SimulationEngine event loop + StepRecord
│   └── fees.py          Fee-accrual model (the key assumption)
├── strategies/          Strategy taxonomy (base + baselines)
│   ├── base.py          Strategy interface
│   ├── passive.py       Passive (wide, fixed) baseline
│   └── reset.py         Reset (re-centring) baseline
├── data/                Data layer
│   ├── base.py          DataSource interface
│   ├── synthetic.py     Synthetic GBM source (room for OU / jump regimes)
│   ├── historical.py    HistoricalParquetSource (real on-chain replay)
│   └── clients/         Ingestion: pool registry + provider fetchers
│       ├── pools.py     PoolSpec registry (extensible)
│       └── dune/        Dune fetch (clmm-fetch) + setup check (clmm-check dune)
├── metrics/             Pure performance-metric functions
├── evaluation/          RESERVED: regime segmentation, comparison, sensitivity
└── reporting/           RESERVED: result tables and plots
experiments/             Runnable synthetic and historical baseline studies
configs/                 RESERVED: YAML experiment specs
tests/                   Focused unit and replay tests
pyproject.toml           Package metadata, dependency groups, console scripts
docs/                    Preliminary project report
```

## Design

The framework is built around **two extension points, both abstract base
classes**, so it can grow without rework:

- **`DataSource`** — where market data comes from. Synthetic GBM and historical
  Parquet sources implement the same interface.
- **`Strategy`** — where and when liquidity is placed. Strategies return only
  *price ranges*; the engine sizes the position from available capital and charges
  transaction costs. This keeps strategies small and pure, and makes the engine
  the single place that handles capital and accounting.

Everything else is plain functions and small data classes. Adding a new strategy
or data source is one new class; adding a new metric is one new pure function of
the recorded history — the engine is never touched.

### Price convention

Throughout the framework, `price` is the price of **token0 denominated in
token1** (e.g. for an ETH–USDC pool with token0 = ETH, `price` is the USDC price
of one ETH). Position values are reported in token1 units.

### Fee model (key modelling assumption)

In a backtest without tick-level data, fees earned by a position must be
*modelled*. The current model is a simple linear liquidity share, applied only
while the position is in range:

```
fee_step = fee_tier × volume × (L / (active_liquidity + L))
```

`active_liquidity` means existing pool liquidity before adding the simulated
position. If it is unavailable, the position is assumed to capture the full
`fee_tier × volume`. Eligibility is currently all-or-none based on one
representative price per bar; partial in-range time within a bar is not modelled.
This important approximation is isolated in `engine.accrue_fee()`.

### Event timing

Each historical state is treated as a bar close. Fees from bar `t` accrue to the
position held during bar `t`; a rebalance decided from the closing state takes
effect afterward. This prevents a strategy from using a bar's close and then
earning fees from that same completed bar.

## Roadmap

- [x] Walking skeleton: engine, v3 math, passive & reset strategies, core metrics
- [x] Historical Parquet source and three-year ETH-USDC 0.05% dataset
- [x] Conventional `src/` package layout and focused engine/data tests
- [ ] Refine the fee-attribution model (data-dependent)
- [ ] Capital-efficiency and risk-adjusted metrics (Sharpe, Sortino, max drawdown)
- [ ] Configuration/runner layer (YAML experiments) and result reporting
- [x] Formal full-period historical experiment runner
- [ ] Market-regime evaluation
- [ ] Optional ETH-USDC 0.30% fee-tier comparison
- [ ] Synthetic market regimes (trending, mean-reverting, high-volatility)
- [ ] Robustness and sensitivity analysis

## Scope

**In scope:** Uniswap v3-style LP simulation, event-driven backtesting, historical
and synthetic data, passive/active/reset strategies, common benchmarking metrics,
reproducible experiments.

**Out of scope (for now):** full blockchain/EVM simulation, smart-contract
execution, tick-bitmap replication, multi-agent ecosystems, reinforcement-learning
agents, real-time execution.
