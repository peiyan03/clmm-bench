# Data clients

The **provider-client** layer of CLMM-Bench: fetchers that pull real pool data
into local Parquet, which is then replayed through the engine via the same
`DataSource` interface as the synthetic source. This README is the single
reference for the layer — the modules themselves carry only short docstrings that
point here.

```
Dune (saved SQL query)  ──clmm-fetch──>  data/*.parquet  ──HistoricalParquetSource──>  engine
        cache once                          local store              replay many times
```

## Design

The layer exists to keep *data acquisition* (online, slow, credential- and
credit-bound) completely separate from *simulation* (offline, fast, deterministic).
A few deliberate choices follow from that:

- **Cache once, backtest many.** A fetch writes Parquet to `data/`; every
  subsequent simulation reads that file with no API calls and no Dune credits. The
  expensive online step happens exactly once per window.
- **One interface, two sources.** Fetched history is replayed through
  `HistoricalParquetSource`, which implements the same `DataSource` contract as the
  synthetic `SyntheticGBMSource`. The engine can't tell real data from synthetic —
  so a strategy is benchmarked identically on both.
- **Month-by-month and resumable.** The pull runs one calendar month per Dune
  execution. This keeps each execution small and cheap, bounds memory, and makes a
  long pull *resumable* — already-downloaded months are skipped, so an interrupted
  fetch continues where it stopped (`--force` re-downloads a window).
- **One query serves every pool.** Token decimals and price orientation are passed
  to the Dune query as parameters (from each pool's `PoolSpec`), so a single saved
  query works for any registered Uniswap v3 pool rather than one query per pool.
- **Lazy optional dependencies.** The clients import `dune-client` / `pandas` only
  inside the functions that need them, so `import clmm_bench.data.clients` never
  requires the optional `[dune]` extra — only actually fetching does.
- **Fail early, not mid-fetch.** `clmm-check` verifies environment and API access
  up front so a misconfiguration surfaces as a clear message before any credits or
  time are spent (see step 2).

## Layout

```
clmm_bench/data/clients/
└── dune/
    ├── fetch.py            clmm-fetch       : run the Dune query, cache bars to Parquet
    └── check.py            clmm-check dune  : pre-flight setup verification
```

Shared pool metadata and the pool registry live one level up in
`clmm_bench/data/pools.py`.

`clmm-check` itself is the check dispatcher (`clmm_bench/data/check.py`); `dune` is
the check registered here and `data` is the Parquet integrity audit
(`clmm_bench/data/audit.py`). A `config` check is a future addition — see that module.

## 1. One-time setup

```bash
pip install -e ".[dune]"                  # dune-client, pandas, pyarrow (+ the package)
export DUNE_API_KEY=...                    # dune.com -> Settings -> API
```

## 2. Verify your setup (recommended)

Before fetching, confirm your environment and Dune access are correct:

```bash
clmm-check dune           # full check, incl. a tiny free live query
clmm-check dune --quick   # offline + auth only (no query execution)
clmm-check --quick        # same: a leading flag targets the dune check
clmm-check                # run every available check (today: just dune)
```

It checks, **in order**:

1. Python version (>= 3.9).
2. `DUNE_API_KEY` is set in the environment.
3. The data packages are importable (`dune-client`, `pandas`, `pyarrow`) — i.e.
   you installed the `[dune]` extra.
4. The key authenticates and the saved query is visible (a free metadata read, no
   credits).
5. *(default; skipped with `--quick`)* A tiny real 1-day fetch through the exact
   same code path as `clmm-fetch`, which proves the full fetch works.

Exit code is `0` only if everything passes, so you can gate the fetch on it:

```bash
clmm-check dune && clmm-fetch
```

## 3. Fetch (cache once)

Pick a pool with `--pool <key>`. Each key is a different token pair and/or fee
tier; the same command works for all of them because decimals and orientation
come from the registry (see [The Dune query](#the-dune-query)).

| `--pool` key | Pair | Fee tier |
|--------------|------|----------|
| `usdc_weth_005` | USDC/WETH | 0.05% (default) |
| `usdc_weth_001` | USDC/WETH | 0.01% |
| `usdc_weth_030` | USDC/WETH | 0.30% |
| `dai_usdc_001` | DAI/USDC | 0.01% |
| `wsteth_weth_001` | wstETH/WETH | 0.01% |
| `wbtc_weth_005` | WBTC/WETH | 0.05% |

```bash
# default: USDC/WETH 0.05%, hourly bars, last 3 years
clmm-fetch

# --- different fee tier, same pair (fee-tier comparison) ---
clmm-fetch --pool usdc_weth_001        # USDC/WETH 0.01%
clmm-fetch --pool usdc_weth_030        # USDC/WETH 0.30%

# --- different token pair ---
clmm-fetch --pool wbtc_weth_005        # WBTC/WETH 0.05%
clmm-fetch --pool dai_usdc_001         # DAI/USDC  0.01%
clmm-fetch --pool wsteth_weth_001      # wstETH/WETH 0.01%

# explicit window / granularity (any pool)
clmm-fetch --pool usdc_weth_030 --start 2023-06-01 --end 2026-06-01 --granularity hour

# re-download a window even if cached
clmm-fetch --pool wbtc_weth_005 --start 2026-05-01 --end 2026-06-01 --force
```

To fetch a pair/tier that isn't listed yet, register it first — see
[Adding another pool](#adding-another-pool).

### Default time frame

| Flag | Default | Meaning |
|------|---------|---------|
| `--start` | **3 years ago** (`today − 3 years`) | inclusive start date |
| `--end` | **today** | exclusive end date |
| `--granularity` | **`hour`** | bar size (`hour` or `day`) |

So a bare `clmm-fetch` run today pulls the **last 3 years of hourly bars** (~26k
rows). Note this window is **relative to the run date** — the start slides forward
every day, so re-running later gives a *different* window.

> **For reproducible datasets, always pin `--start`/`--end`.** The dissertation's
> results must be traceable to an exact window; don't rely on the rolling default.
> Pin an explicit window, e.g.:
>
> ```bash
> clmm-fetch --pool <key> --start 2023-06-01 --end 2026-06-01 --granularity hour
> ```
>
> (The current study bundle spans roughly 2023-06 → 2026-06 hourly; record the
> exact `--start`/`--end` you ran alongside the results for the reproducibility
> appendix.)

Output:

| Path | What |
|------|------|
| `data/raw/<pool>/<YYYY-MM>_<gran>.parquet` | per-month cache (resumable — re-running skips cached months) |
| `data/<pool>_<gran>.parquet` | merged file the backtest reads |

**Naming convention** (relied on for auto-deriving the annualisation frequency):
`<token0>_<token1>_<feetier>_<granularity>.parquet`, i.e. `<poolkey>_<granularity>`
where the pool key is `<token0>_<token1>_<feetier>` (e.g. `usdc_weth_005_hour.parquet`).
The granularity is always the trailing `_`-token, so
`metrics.periods_per_year_from_dataset(name)` can resolve it (`hour` → 8760).

> The console scripts (`clmm-fetch`, `clmm-check`) are installed by
> `pip install -e .`. Without installing you can run the modules directly, e.g.
> `python -m clmm_bench.data.clients.dune.fetch`.

## 4. Backtest (replay many times, offline)

```python
from clmm_bench import (
    HistoricalParquetSource, Pool, SimulationEngine, PassiveStrategy, metrics,
)
from clmm_bench.data.pools import get_pool

spec   = get_pool("usdc_weth_005")
source = HistoricalParquetSource("data/usdc_weth_005_hour.parquet",
                                 liquidity_scale=spec.liquidity_scale)
engine = SimulationEngine(source, PassiveStrategy(width=0.5), spec.to_pool(),
                          initial_capital=10_000.0)
records = engine.run()
print(metrics.total_return(records, 10_000.0))
```

`start=` / `end=` on the source restrict the replay window without re-fetching,
which is how you compare strategies across market regimes (bull / bear / calm).

## The Dune query

Saved query **`7981577`** — the generalised multi-pool OHLCV+liquidity query. It
**supersedes `7655686`**, which hardcoded USDC(6)/WETH(18) decimals and price
inversion; `7981577` takes those as parameters so one query serves every pool.

Parameters (all supplied by the fetcher from the pool's `PoolSpec`):
`pool_address`, `start_date`, `end_date`, `granularity`, `decimals0`, `decimals1`,
`invert_price`.

One row per bar:

| column | meaning |
|--------|---------|
| `ts` | bar start (UTC) |
| `swap_count` | swaps in the bar |
| `price_open/high/low/close` | numeraire per base (e.g. **USDC per ETH**), already oriented per `invert_price` |
| `volume_numeraire` | volume in the numeraire (token1) — the engine's fee `volume` |
| `volume_base` | volume in the base (token0), for reference |
| `liquidity_close` | raw on-chain active liquidity at the last swap |

> **Legacy schema.** Parquet written by the old query `7655686` names the volume
> columns `volume_usdc` / `volume_weth`. `HistoricalParquetSource` accepts
> `volume_usdc` as a synonym for `volume_numeraire`, so old files still replay.

## Conventions (don't get these wrong)

- **Price may be inverted.** The framework convention is `price` = numeraire per
  base (e.g. USDC per ETH, ~2000), with `token0` the base and `token1` the
  numeraire. The on-chain pool may store the opposite orientation (e.g. the
  USDC/WETH pool is token0=USDC, token1=WETH), so the query inverts when the pool's
  `PoolSpec.invert_price` is set.
- **Liquidity is rescaled.** `active_liquidity = liquidity_close * liquidity_scale`,
  where `liquidity_scale = 10 ** (-(dec0+dec1)/2)` (= `1e-12` for USDC(6)/WETH(18)).
  This is derived automatically from the pool's `decimals0`/`decimals1`, so it is
  correct by construction for any pool you register.

## Adding another pool

Register a `UniswapV3PoolSpec` in `clmm_bench/data/pools.py` (address, fee tier,
token decimals, labels), then `clmm-fetch --pool <key>`:

```python
register_pool(UniswapV3PoolSpec(
    key="usdc_weth_030", address="0x...", label="USDC/WETH 0.30%",
    fee_tier=0.003, decimals0=6, decimals1=18, token0="ETH", token1="USDC",
    invert_price=True,
))
```

Because decimals and orientation are query parameters, query `7981577` works for
any Uniswap v3 pool with no SQL change. For a different *protocol*, subclass
`PoolSpec` (e.g. a future `UniswapV4PoolSpec`) and give it the right
`liquidity_scale` / `to_pool()`.

Once registered, the key is immediately usable as `clmm-fetch --pool <key>` — it
joins the table in [Fetch (cache once)](#3-fetch-cache-once).
