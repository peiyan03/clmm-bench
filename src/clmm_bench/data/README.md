# Data layer

What lives in `clmm_bench/data/`: the `DataSource` contract the engine consumes,
the sources that implement it, the pool registry, and the offline tools that
produce and validate the files on disk.

> **Fetching is documented separately.** Installing the Dune extra, `DUNE_API_KEY`,
> `clmm-fetch`, the saved query's schema, the price/liquidity conventions, and
> registering a pool all live in [`clients/README.md`](clients/README.md). Each
> module's own docstring is the detailed reference for that module. This page is
> the *map* of the package: the layering, the registry's contents, and the
> audit → clean → replay path — the things no single docstring covers.

## Two layers, one dependency rule

The `__init__.py` exports are the boundary — `DataSource`, `HistoricalParquetSource`,
`SyntheticGBMSource`, `PoolSpec`, `register_pool`, `get_pool`. `audit.py`,
`clean.py`, and `clients/` are deliberately **not** exported.

| | Runtime layer | Offline tooling layer |
|---|---|---|
| Modules | `base`, `synthetic`, `historical`, `pools` | `clients/`, `audit`, `clean` |
| Imported by | the engine, every experiment | nobody — invoked as commands |
| Runs | every simulation step | once per dataset |
| Cost | free, deterministic, offline | slow, credential- and credit-bound |
| Deps | stdlib; `pandas` lazy in `historical` | `pandas`, `pyarrow`, `dune-client` |

The tooling layer *produces* files; the runtime layer *consumes* them. Nothing in
`core/`, `engine/`, `strategies/`, or `metrics/` may import the tooling layer —
that separation is what keeps a backtest reproducible without network access.

## The modules

| Module | Role (detail is in the module docstring) |
|---|---|
| `base.py` | the `DataSource` ABC — one method, `stream() -> Iterator[MarketState]` |
| `synthetic.py` | `SyntheticGBMSource` — a seeded GBM path for demos/smoke-tests; **not** a market model |
| `historical.py` | `HistoricalParquetSource` — replays a merged Parquet as `MarketState`s |
| `pools.py` | the registry: `PoolSpec` / `UniswapV3PoolSpec`, `register_pool`, `get_pool` |
| `audit.py` | `clmm-check data` — read-only integrity gate on a fetched dataset |
| `clean.py` | the one transform — drops price outliers into `data/clean/` |
| `clients/` | ingestion: fetchers that produce the Parquet ([its README](clients/README.md)) |

### The contract worth internalising

`DataSource.stream()` yields `MarketState`s (`timestamp`, `price`, `volume`,
`active_liquidity`) in chronological order; `__iter__` delegates to it. Two
consequences the design leans on:

- **The engine cannot tell synthetic from historical data** — same type, same
  method — so a strategy is benchmarked identically on either. (`DataSource` and
  `Strategy` are the framework's two extension points.)
- **A source is configuration, not loaded data.** `stream()` is called fresh per
  run; `HistoricalParquetSource` re-reads its Parquet each time.

**One price gotcha:** `price` is token0 in token1 units. For `wbtc_weth_005` the
numeraire is WETH, so that pool's returns are **ETH-denominated, not USD** — a real
difference when reading results across pools, not a labelling detail. (Price
inversion and liquidity scaling: [clients/README](clients/README.md#conventions-dont-get-these-wrong).)

## The registry — a study design

`pools.py`'s per-pool comments carry the full rationale; addresses, decimals, and
on-chain ordering were verified against Dune on 2026-07-14, 12-month volumes from
`dex.trades` (0.05% and the 1% exclusion re-checked 2026-07-16).

**Fee-tier axis** — one ETH/USD price path, three fee/liquidity regimes:

| Key | 12m vol | Note |
|---|---|---|
| `usdc_weth_005` | $38.1B | canonical study pool, deepest ETH/USDC |
| `usdc_weth_030` | $4.0B | the second tier from the preliminary report |
| `usdc_weth_001` | $17.4B | registered but **excluded** from the study window (below) |

**Volatility ladder** — different price processes, testing whether the optimal
range width is volatility-dependent (Cartea et al. 2024, Predictable Loss): the
mechanism predicts backtest overfitting should *fall* as pair volatility falls.

| Key | 12m vol | Role |
|---|---|---|
| `dai_usdc_001` | $2.1B | near-zero relative vol — the control (DAI over USDT, to sidestep Tether reserve-transparency issues) |
| `wsteth_weth_001` | $5.8B | very low — wstETH drifts with ETH rather than swinging |
| `wbtc_weth_005` | $8.3B | moderate, a genuinely different process from ETH/USD |

Two exclusions are themselves findings, kept visible rather than silently dropped:

- **`usdc_weth_001`** — registered but must not be fetched for the main study.
  Despite *more* swaps than the 0.05% pool, only 80.3% of hours have any swap and
  the sparse months are the **early** ones — exactly the walk-forward training
  folds. Kept in the registry so the decision is reproducible.
- **USDC/WETH 1%** (`0x7bea…c387`) — not registered; the address is recorded in a
  comment so nobody re-adds it. ~$9M 12m volume (~44 swaps/day), over three orders
  of magnitude below the 0.05% pool — too thin for a credible backtest (most hourly
  bars carry zero/one swap, the same failure mode as thin-pool spikes). Re-verified
  2026-07-16.

## File lifecycle

```
Dune ──clmm-fetch──> data/raw/<pool>/<YYYY-MM>_hour.parquet   per-month, resumable
                              │ merge
                              ▼
                     data/<pool>_hour.parquet                  raw merged — never edited
                              │
        clmm-check data ──────┤ read-only gate; FAIL = stop
                              │
        python -m clmm_bench.data.clean
                              ▼
                     data/clean/<pool>_hour.parquet            derived analysis input
                              │
                     HistoricalParquetSource ──> engine
```

**fetch → audit → clean → replay.** Audit is the gate — only `FAIL` stops a run;
coverage gaps and in-band thin-liquidity spikes are `WARN`, because an hour with no
swaps is a real quiet hour, not missing data. Clean is the only transform: it drops
`price_close` bars that are either **out of the `price_sanity` band** (decimals
errors) or **thin-liquidity spikes** (>30% off the local rolling median in a
low-swap hour), writing to `data/clean/` and leaving the merged file immutable.
Dropped bars become forward-filled quiet hours under the hourly reindex.

Two load-bearing facts the runners depend on:

- **The runners auto-select `data/clean/` when it holds any Parquet, else `data/`**
  (`default_data_dir()` in the experiment runners), so cleaning changes what a
  backtest reads with no flag passed. `--data-dir` / `--data` override it.
- **The `<poolkey>_<granularity>.parquet` name is parsed:** the trailing token
  gives the annualisation frequency (`hour` → 8760) via
  `metrics.periods_per_year_from_dataset`.

## Getting a source right

The snippet worth copying — two of its lines are the ones people get wrong:

```python
from clmm_bench import HistoricalParquetSource
from clmm_bench.data.pools import get_pool

spec = get_pool("wbtc_weth_005")
source = HistoricalParquetSource(
    "data/clean/wbtc_weth_005_hour.parquet",
    liquidity_scale=spec.liquidity_scale,  # NOT the 1e-12 constructor default
    reindex="hour",                        # uniform hourly decision cadence
    start="2023-06-01", end="2026-06-01",  # pin the window; the fetch default slides
)
```

Silent-wrongness checklist, in the order the mistakes actually happen — **none of
these raise an error**:

1. **`liquidity_scale` left at the default** → fee share wrong by orders of
   magnitude for any non-USDC/WETH pool.
2. **`price_sanity` unset on a new pool** → the decimals guard is off; `clmm-check
   data` can only `WARN`.
3. **`reindex` omitted in a cross-pool comparison** → pools get different numbers
   of rebalance opportunities.
4. **Unpinned window** → the fetch default is relative to the run date and slides
   daily, so the dataset is not reproducible.
5. **Reading `data/` while the runners read `data/clean/`** → comparing against
   numbers nobody else has.

## Extending

- **New pool** — register a `UniswapV3PoolSpec` and set `price_sanity`; steps and
  the query parameterisation are in
  [clients/README](clients/README.md#adding-another-pool).
- **New protocol / chain family** — subclass `PoolSpec` / `UniswapV3PoolSpec` when
  the *behaviour* differs (e.g. a different liquidity-scaling rule), then register
  instances of it.
- **New source** — implement `DataSource.stream()`, yield `MarketState` in
  chronological order, export it from `__init__.py`. The engine is untouched.
- **New provider** — add a package under `clients/`, keep its imports lazy, and
  have it write the same Parquet schema.

## Tests

`tests/data/` mirrors this package: `test_data.py`, `test_synthetic.py`,
`test_pools.py`, `test_audit.py`, `test_clean.py`, `test_dune_fetch.py`,
`test_dune_check.py`.
