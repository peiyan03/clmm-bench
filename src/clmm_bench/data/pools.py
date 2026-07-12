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
from typing import Dict, TypeVar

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
# The canonical study pool: Uniswap v3 USDC/WETH 0.05% on Ethereum mainnet.
# On-chain token order is token0 = USDC (6dp), token1 = WETH (18dp); the
# framework orients prices as USDC per ETH, so the ingestion query inverts.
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
    )
)
