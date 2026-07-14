# Data clients

The **provider-client** layer of CLMM-Bench: fetchers that pull real pool data
into local Parquet, which is then replayed through the engine via the same
`DataSource` interface as the synthetic source.

```
Dune (saved SQL query)  ──clmm-fetch──>  data/*.parquet  ──HistoricalParquetSource──>  engine
        cache once                          local store              replay many times
```

## Layout

```
clmm_bench/data/clients/
└── dune/
    ├── fetch.py            clmm-fetch       : run the Dune query, cache bars to Parquet
    └── check.py            clmm-check dune  : pre-flight setup verification
```

Shared pool metadata and the pool registry live one level up in
`clmm_bench/data/pools.py`.

`clmm-check` itself is the project-wide check dispatcher (`clmm_bench/check.py`);
`dune` is the check registered here. Future checks (`data`, `config`, ...) plug
into the same command — see that module.

The provider clients import `dune-client` / `pandas` **lazily**, so importing
`clmm_bench.data.clients` never requires the optional data dependencies.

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
clmm-check                # run every available check (today: just dune)
```

It checks, in order: Python version, `DUNE_API_KEY`, the data packages, that your
key authenticates and the saved query is visible, and (by default) that a real
1-day fetch works through the same code path as `clmm-fetch`. Exit code is `0`
only if everything passes, so you can gate the fetch on it:

```bash
clmm-check dune && clmm-fetch
```

## 3. Fetch (cache once)

```bash
# default: USDC/WETH 0.05%, hourly bars, last 3 years
clmm-fetch

# explicit window / granularity
clmm-fetch --start 2023-06-01 --end 2026-06-01 --granularity hour
```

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

The pull is **month-by-month and resumable**: interrupt it and re-run to
continue. Use `--force` to re-download a window.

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

Saved query **`7655686`** — *"CLMM-Bench: USDC/WETH 0.05% hourly OHLCV+liquidity"*
(https://dune.com/queries/7655686). Parameterised by `pool_address`,
`start_date`, `end_date`, `granularity`. One row per bar:

| column | meaning |
|--------|---------|
| `ts` | bar start (UTC) |
| `swap_count` | swaps in the bar |
| `price_open/high/low/close` | **USDC per ETH** (on-chain price inverted: pool is token0=USDC, token1=WETH) |
| `volume_usdc` | USDC volume — the engine's fee `volume` (token1 numeraire) |
| `volume_weth` | WETH volume (reference) |
| `liquidity_close` | raw on-chain active liquidity at the last swap |

## Conventions (don't get these wrong)

- **Price is inverted.** The framework uses token0=ETH, token1=USDC, `price` =
  USDC per ETH (~2000). The on-chain pool is token0=USDC, token1=WETH, so the
  query computes `(|amount0|/1e6) / (|amount1|/1e18)`. A pool's orientation is
  recorded by `PoolSpec.invert_price`.
- **Liquidity is rescaled.** `active_liquidity = liquidity_close * liquidity_scale`,
  where `liquidity_scale = 10 ** (-(dec0+dec1)/2) = 1e-12` for USDC(6)/WETH(18).
  This is derived automatically from the pool's `decimals0`/`decimals1`, so it is
  correct by construction for any pool you register.

## Adding another pool

Register a `UniswapV3PoolSpec` instance in `clmm_bench/data/pools.py` (address,
fee tier, token decimals, labels), then `clmm-fetch --pool <key>`:

```python
register_pool(UniswapV3PoolSpec(
    key="usdc_weth_030", address="0x...", label="USDC/WETH 0.30%",
    fee_tier=0.003, decimals0=6, decimals1=18, token0="ETH", token1="USDC",
    invert_price=True,
))
```

The same query works for any Uniswap v3 pool **with the same token decimals**;
pools with different decimals need the `1e6`/`1e18` factors in the SQL adjusted
(or generalise via a token-decimals join). For a different *protocol*, subclass
`PoolSpec` (e.g. a future `UniswapV4PoolSpec`).
