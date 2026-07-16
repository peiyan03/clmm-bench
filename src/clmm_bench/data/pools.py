"""On-chain pool specifications and the pool registry.

``PoolSpec`` describes a pool for data ingestion: address, decimals, fee tier,
and unit-conversion conventions. ``PoolSpec.to_pool()`` converts it into the
lightweight simulation ``Pool`` used by the engine.

Extending
---------
* **Add a specific pool** -- register one instance::

      register_pool(UniswapV3PoolSpec(key="...", address="0x...", ...))

* **Add a new protocol / chain family** -- subclass :class:`PoolSpec` (or
  :class:`UniswapV3PoolSpec`) when the *behaviour* differs (e.g. a different
  liquidity-scaling rule), then register instances of it.

This module is pure standard library, so it can be imported anywhere in the
framework without the optional data dependencies.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, TypeVar

from ..core.pool import Pool


@dataclass(frozen=True)
class PoolSpec:
    """On-chain identity of a pool (protocol-agnostic base).

    Attributes
    ----------
    key:
        Short registry handle, e.g. ``"usdc_weth_005"``.
    address:
        Pool contract address (EIP-55 checksummed) on its chain.
    label:
        Human-readable name for reports, e.g. ``"USDC/WETH 0.05%"``.
    fee_tier:
        Swap fee as a fraction (``0.0005`` for the 0.05% pool).
    decimals0, decimals1:
        ERC-20 decimals of the pool's two tokens. Used only to derive
        :attr:`liquidity_scale`, which is symmetric in the two, so their order
        does not matter.
    token0, token1:
        Framework-facing token symbols (numeraire = ``token1``). These follow
        the *framework* orientation, which may differ from the on-chain token
        order (see :attr:`invert_price`).
    chain:
        Chain the pool is deployed on (default ``"ethereum"``).
    invert_price:
        Whether the raw on-chain price (token1 per token0) must be inverted to
        match the framework convention (price of ``token0`` in ``token1``). The
        ingestion query is responsible for applying this.
    price_sanity:
        Optional ``(low, high)`` plausibility band for ``price`` (numeraire per
        base). This is **not** a market forecast -- it is a *decimals guard*, and
        it should be set deliberately wide. A wrong ``decimals0``/``decimals1``
        or a wrong ``invert_price`` produces a price off by many orders of
        magnitude, which looks like perfectly plausible data until something
        checks it. ``clmm-check data`` fails loudly if any bar falls outside.
    """

    key: str
    address: str
    label: str
    fee_tier: float
    decimals0: int
    decimals1: int
    token0: str = "TOKEN0"
    token1: str = "TOKEN1"
    chain: str = "ethereum"
    invert_price: bool = False
    price_sanity: Optional[Tuple[float, float]] = None

    def to_pool(self) -> Pool:
        """Return the simulation-side :class:`~clmm_bench.core.pool.Pool` descriptor."""
        return Pool(fee_tier=self.fee_tier, token0=self.token0, token1=self.token1)


POOL_REGISTRY: Dict[str, PoolSpec] = {}
PoolSpecT = TypeVar("PoolSpecT", bound=PoolSpec)


def register_pool(spec: PoolSpecT) -> PoolSpecT:
    """Add ``spec`` to the registry under ``spec.key`` and return it (same type).

    Raises :class:`ValueError` if the key is already registered, so duplicate
    definitions fail loudly rather than silently shadowing one another.
    """
    if spec.key in POOL_REGISTRY:
        raise ValueError(f"pool key already registered: {spec.key!r}")
    POOL_REGISTRY[spec.key] = spec
    return spec


def get_pool(key: str) -> PoolSpec:
    """Return the registered :class:`PoolSpec` for ``key``.

    Raises :class:`KeyError` listing the known keys if ``key`` is not registered.
    """
    try:
        return POOL_REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"unknown pool {key!r}; registered pools: {sorted(POOL_REGISTRY)}"
        ) from None


# --- Uniswap v3 pools -------------------------------------------------------
@dataclass(frozen=True)
class UniswapV3PoolSpec(PoolSpec):
    """Uniswap v3-specific pool metadata.

    This class adds the Uniswap v3 liquidity-scaling convention used when raw
    on-chain pool liquidity is replayed by :class:`HistoricalParquetSource`.
    Specific pools should usually be registered as instances of this class.
    """

    @property
    def liquidity_scale(self) -> float:
        """Convert raw Uniswap v3 liquidity into framework liquidity units.

        Raw v3 liquidity is stored in token-base units, while the framework's
        simulated position liquidity uses human token units. The conversion uses
        the geometric mean of the two token decimal scales:

        .. code-block:: text

            liquidity_scale = 10 ** (-(decimals0 + decimals1) / 2)
            active_liquidity = raw_liquidity * liquidity_scale

        For USDC(6)/WETH(18), this gives ``10 ** -12``. This makes historical
        pool liquidity comparable with the simulated position liquidity ``L`` in
        the fee-share calculation.
        """
        return 10 ** (-(self.decimals0 + self.decimals1) / 2)


# --- Built-in pools ---------------------------------------------------------
# All addresses, decimals, and on-chain token ordering below were verified
# against Dune on 2026-07-14 (uniswap_v3_ethereum.Factory_evt_PoolCreated +
# tokens.erc20), not taken from documentation. Twelve-month USD volumes quoted
# in the comments are from dex.trades over 2025-07-14 -> 2026-07-14 and are the
# reason each pool was (or was not) selected.
#
# ``decimals0``/``decimals1`` are the ON-CHAIN token0/token1 decimals, whereas
# ``token0``/``token1`` are the FRAMEWORK labels (base, numeraire). When the
# framework's base is on-chain token1, ``invert_price=True`` and the ingestion
# query flips both the price and which amount counts as numeraire volume.

# --- Fee-tier axis: same ETH/USD price path, three live fee/liquidity regimes.
# On-chain token0 = USDC (6dp), token1 = WETH (18dp); the framework orients
# prices as USDC per ETH, so the ingestion query inverts.

# The canonical study pool. $38.1B 12m volume -- the deepest ETH/USDC pool.
USDC_WETH_005 = register_pool(
    UniswapV3PoolSpec(
        key="usdc_weth_005",
        address="0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640",
        label="USDC/WETH 0.05%",
        fee_tier=0.0005,
        decimals0=6,
        decimals1=18,
        token0="ETH",
        token1="USDC",
        invert_price=True,
        price_sanity=(100.0, 20_000.0),
    )
)

# $17.4B 12m volume and 5.5M swaps -- MORE trades than the 0.05% pool. But it is
# EXCLUDED FROM THE STUDY WINDOW: it only became continuously active in Aug 2024.
# Hourly bars present per month (of ~720-744), 2023-06 -> 2026-06:
#     2023-07: 172 (23%)   2024-02: 198 (28%)   2024-06: 213 (30%)
#     2023-09: 306 (42%)   2024-04: 219 (30%)   2024-07: 567 (76%)
#                                               2024-08: 740 (99%)  <- turns on
#                                               2024-10: 744 (100%)
# Only 21,130 of 26,304 hours (80.3%) have any swap, and the sparse months are the
# EARLY ones -- exactly the walk-forward training folds. Its huge swap count is
# almost entirely post-Aug-2024. Registered for reproducibility of this decision;
# do not fetch it for the main study. (Verified on Dune, 2026-07-14.)
USDC_WETH_001 = register_pool(
    UniswapV3PoolSpec(
        key="usdc_weth_001",
        address="0xE0554a476A092703abdB3Ef35c80e0D76d32939F",
        label="USDC/WETH 0.01%",
        fee_tier=0.0001,
        decimals0=6,
        decimals1=18,
        token0="ETH",
        token1="USDC",
        invert_price=True,
        price_sanity=(100.0, 20_000.0),
    )
)

# $4.0B 12m volume. The second tier promised in the preliminary report.
USDC_WETH_030 = register_pool(
    UniswapV3PoolSpec(
        key="usdc_weth_030",
        address="0x8ad599c3A0ff1De082011EFDDc58f1908eb6e6D8",
        label="USDC/WETH 0.30%",
        fee_tier=0.003,
        decimals0=6,
        decimals1=18,
        token0="ETH",
        token1="USDC",
        invert_price=True,
        price_sanity=(100.0, 20_000.0),
    )
)

# NOTE: the USDC/WETH 1% pool (0x7bea39867e4169dbe237d55c8242a8f2fcdcc387) is
# deliberately NOT registered: $9.2M 12m volume, four orders of magnitude below
# the 0.05% pool. It is an effectively dead market and would not support a
# credible LP backtest.

# --- Volatility ladder: different price processes, to test whether the optimal
# range width is volatility-dependent (Cartea et al. 2024, Predictable Loss).
# The mechanism predicts backtest overfitting should FALL as pair volatility falls.

# Near-zero relative volatility (stable/stable). The control pool. $2.1B 12m
# volume. DAI + USDC deliberately chosen over USDC/USDT to avoid Tether's
# reserve-transparency issues. On-chain token0 = DAI (18dp), token1 = USDC (6dp);
# framework price is already USDC per DAI, so no inversion.
DAI_USDC_001 = register_pool(
    UniswapV3PoolSpec(
        key="dai_usdc_001",
        address="0x5777d92f208679DB4b9778590Fa3CAB3aC9e2168",
        label="DAI/USDC 0.01%",
        fee_tier=0.0001,
        decimals0=18,
        decimals1=6,
        token0="DAI",
        token1="USDC",
        invert_price=False,
        price_sanity=(0.5, 2.0),
    )
)

# Very low relative volatility: wstETH tracks ETH (liquid-staking derivative),
# so the pair drifts slowly rather than swinging. $5.8B 12m volume -- a deep,
# economically important pool, not a toy. Numeraire is WETH, so returns for this
# pool are ETH-denominated, not USD-denominated.
WSTETH_WETH_001 = register_pool(
    UniswapV3PoolSpec(
        key="wsteth_weth_001",
        address="0x109830a1AAaD605BbF02a9dFA7B0B92EC2FB7dAa",
        label="wstETH/WETH 0.01%",
        fee_tier=0.0001,
        decimals0=18,
        decimals1=18,
        token0="wstETH",
        token1="WETH",
        invert_price=False,
        price_sanity=(0.9, 3.0),
    )
)

# Moderate volatility, and a genuinely different price process from ETH/USD --
# tests that any overfitting result is not an ETH artefact. $8.3B 12m volume.
# Numeraire is WETH, so returns are ETH-denominated.
WBTC_WETH_005 = register_pool(
    UniswapV3PoolSpec(
        key="wbtc_weth_005",
        address="0x4585FE77225b41b697C938B018E2Ac67Ac5a20c0",
        label="WBTC/WETH 0.05%",
        fee_tier=0.0005,
        decimals0=8,
        decimals1=18,
        token0="WBTC",
        token1="WETH",
        invert_price=False,
        price_sanity=(1.0, 200.0),
    )
)
