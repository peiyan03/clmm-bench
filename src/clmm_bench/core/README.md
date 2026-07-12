# Core package

The stable foundation of CLMM-Bench: the domain objects and the Uniswap v3 math
that everything else (data sources, engine, strategies, metrics) depends on. It
is deliberately small — a few immutable dataclasses plus a module of pure
functions — and has no third-party dependencies.

**Dependency order:** `v3_math` is the base; `LPPosition` delegates to it; `Pool`
and `MarketState` are independent descriptors. Nothing in `core` imports from any
other `clmm_bench` package.

Public API (re-exported from `clmm_bench.core`): `MarketState`, `Pool`,
`LPPosition`, `v3_math`.

---

## `MarketState` — `market.py`

The single, immutable data record that flows through the simulation: the contract
between a data source and the engine. Frozen dataclass.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `timestamp` | `float` | — | Step index or epoch time; ordering/labelling only. |
| `price` | `float` | — | Price of token0 in token1 units (see [Conventions](#conventions)). |
| `volume` | `float` | `0.0` | Trading volume in token1 units over the elapsed step; drives fee accrual. |
| `active_liquidity` | `Optional[float]` | `None` | Total liquidity active at the current price; lets the fee model account for liquidity competition. `None` falls back to a simpler assumption. |

Validated in `__post_init__`: `price` must be positive and finite; `volume` and
`active_liquidity` (when given) must be non-negative and finite. Kept minimal on
purpose — extra fields (realised volatility, gas price, ...) can be added without
reshaping the engine.

## `Pool` — `pool.py`

Static description of a CLMM pool for the simulation side. Frozen dataclass.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `fee_tier` | `float` | — | Swap fee as a fraction, e.g. `0.0005` (0.05%) or `0.003` (0.30%). |
| `token0`, `token1` | `str` | `"TOKEN0"` / `"TOKEN1"` | Human-readable token symbols, for reporting only. |

Validated in `__post_init__`: `fee_tier` must lie in `[0, 1)` and be finite.

> Note: this is the lightweight *simulation* descriptor. The richer *ingestion*
> identity of a pool (on-chain address, decimals, price/liquidity conventions)
> lives in `clmm_bench.data.pools.PoolSpec`, whose `.to_pool()` produces a `Pool`.

## `LPPosition` — `position.py`

The **principal** of a concentrated-liquidity position — its range and liquidity.
Deliberately holds no fee state: fee bookkeeping is done by the engine so fees
survive rebalances that replace the position object.

| Field | Type | Meaning |
|---|---|---|
| `lower`, `upper` | `float` | Price bounds of the range (`0 < lower < upper`). |
| `liquidity` | `float` | The position's liquidity `L` (non-negative). |

Methods (all delegate to `v3_math`, all take the current `price`):

- `is_in_range(price) -> bool` — whether the position is currently earning fees.
- `amounts(price) -> (token0, token1)` — the token reserves it holds.
- `value(price) -> float` — its value in token1 units (excludes fees).

Validated in `__post_init__`: requires `0 < lower < upper` and non-negative,
finite `liquidity`.

## `v3_math` — `v3_math.py`

The numerical foundation: pure, side-effect-free functions covered by
`tests/test_v3_math.py`. Everything downstream (valuation, fee accrual, metrics)
depends on these being correct, so they are isolated here.

Constant: `TICK_BASE = 1.0001` — Uniswap v3 discretises prices onto ticks where
each tick is a 0.01% (one basis point) step, `price(tick) = TICK_BASE ** tick`.

| Function | Returns |
|---|---|
| `price_to_tick(price)` | Real-valued tick index for `price` (not rounded to tick spacing). |
| `tick_to_price(tick)` | Price at a tick index (inverse of `price_to_tick`). |
| `in_range(price, lower, upper)` | Whether `lower <= price < upper` (half-open). |
| `position_amounts(L, price, lower, upper)` | `(amount0, amount1)` reserves; three regimes (below range → all token0, in range → mix, above range → all token1). |
| `position_value(L, price, lower, upper)` | Position value in token1: `amount0 * price + amount1`. |
| `liquidity_for_value(value, price, lower, upper)` | Inverse of `position_value`: the `L` that consumes a token1 budget over a range. |

## Conventions

- **Price.** `price` (p) is the price of *token0 denominated in token1* — how many
  units of token1 one unit of token0 is worth. For an ETH–USDC pool with
  token0 = ETH and token1 = USDC, `price` is the USDC price of one ETH (~2000).
- **Numeraire.** Values from `position_value` are in token1 units (USDC here).
- **Range.** A position is defined by liquidity `L` and a half-open range
  `[lower, upper)`; it earns fees only while `lower <= price < upper`.

These match the root `README.md` "Price convention" note. References: Adams et al.
(2021), *Uniswap v3 Core*; Elsts (2021), *Liquidity Math in Uniswap v3*.
