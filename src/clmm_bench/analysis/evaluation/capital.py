"""Per-pool capital and gas resolution in comparable dollar terms.

``initial_capital`` and ``rebalance_gas_cost`` are both denominated in **token1**
(the pool's numeraire), and the numeraire is *not* the same across the study pools:
USDC for the USDC-quoted pools, but WETH for ``wsteth_weth_001`` and
``wbtc_weth_005``. A single token1 capital is therefore a different real position
size in every pool -- at ``capital=10_000`` the WETH pools run at roughly $25M,
about 2,580x the USDC pools, which pushes ``wbtc_weth_005`` to ~23% of the pool's
own active liquidity and breaks the fee model's price-taker assumption. It also
confounds the volatility dose-response with capital scale.

This module resolves one **USD** capital target into per-pool token1 units via each
pool's numeraire USD price, and expresses gas as a fixed **fraction of that capital**
so the gas/capital ratio -- the only thing that matters for the overfitting
diagnostics -- is held constant across pools. WETH's USD price is taken from the
median ``price_close`` of the USDC/WETH 0.05% pool over the same study window, so the
conversion is reproducible from the repository's own data rather than a hand-entered
constant. The resolved numbers are recorded in each runner's ``config.json``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from clmm_bench.analysis.evaluation.selection import data_path_for_pool
from clmm_bench.data.pools import get_pool

# Numeraires that are US-dollar stablecoins (price ~= $1).
STABLE_NUMERAIRES = frozenset({"USDC", "USDT", "DAI"})

# Reference pool whose median close gives WETH's USD price (token0=ETH, token1=USDC,
# so ``price_close`` is USDC-per-ETH = the ETH/USD price in the framework convention).
WETH_PRICE_POOL = "usdc_weth_005"


def add_capital_args(parser) -> None:
    """Register the shared capital/gas flags on an ``argparse`` parser.

    The comparable-across-pools path is ``--capital-usd`` + ``--gas-frac``. The
    token1 ``--capital`` / ``--rebalance-gas-cost`` flags are escape hatches that,
    when given, are applied verbatim to every pool (legacy / exact reproduction).
    """
    parser.add_argument(
        "--capital-usd", type=float, default=10_000.0,
        help="position size in USD, resolved per pool via the numeraire's USD price "
             "(default 10000)")
    parser.add_argument(
        "--gas-frac", type=float, default=0.0,
        help="per-rebalance gas as a fraction of capital, held fixed across pools "
             "(e.g. 0.0025 = 0.25%%); resolved to token1 units per pool")
    parser.add_argument(
        "--capital", type=float, default=None,
        help="token1 capital override applied to EVERY pool (bypasses --capital-usd)")
    parser.add_argument(
        "--rebalance-gas-cost", type=float, default=None,
        help="token1 gas override applied to EVERY pool (bypasses --gas-frac)")


def resolver_from_args(args, data_dir: Optional[Path]) -> "CapitalResolver":
    """Build a :class:`CapitalResolver` from parsed args + the resolved data dir."""
    return CapitalResolver(
        capital_usd=args.capital_usd,
        gas_frac=args.gas_frac,
        capital_override=args.capital,
        gas_override=args.rebalance_gas_cost,
        start=args.start,
        end=args.end,
        data_dir=data_dir,
        granularity=args.granularity,
    )


@dataclass(frozen=True)
class PoolCapital:
    """The token1-denominated capital and gas actually used for one pool."""

    pool_key: str
    numeraire: str
    numeraire_usd_price: Optional[float]   # None when a token1 --capital override is used
    capital_usd: Optional[float]           # None when a token1 --capital override is used
    initial_capital: float      # token1 units
    gas_frac: Optional[float]              # None when a token1 --rebalance-gas-cost override is used
    rebalance_gas_cost: float    # token1 units
    price_source: str

    def as_config(self) -> dict:
        """JSON-serialisable record for a runner's ``config.json``."""
        return {
            "pool": self.pool_key,
            "numeraire": self.numeraire,
            "numeraire_usd_price": self.numeraire_usd_price,
            "capital_usd": self.capital_usd,
            "initial_capital": self.initial_capital,
            "gas_frac": self.gas_frac,
            "rebalance_gas_cost": self.rebalance_gas_cost,
            "price_source": self.price_source,
        }


def _median_close(pool_key: str, start: str, end: str, data_dir: Optional[Path],
                  granularity: str) -> float:
    """Median ``price_close`` of ``pool_key`` over ``[start, end)`` (UTC)."""
    path = data_path_for_pool(pool_key, granularity, data_dir)
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path, columns=["ts", "price_close"])
    ts = pd.to_datetime(df["ts"], utc=True)
    window = (ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end))
    closes = df.loc[window, "price_close"].dropna()
    if closes.empty:
        raise ValueError(
            "no {} closes in [{}, {}) to price the WETH numeraire".format(pool_key, start, end)
        )
    return float(closes.median())


class CapitalResolver:
    """Resolves USD capital + gas fraction into per-pool token1 quantities.

    A ``--capital`` / ``--rebalance-gas-cost`` (token1) override, when supplied, is
    passed through verbatim to every pool -- this reproduces the pre-fix behaviour
    and the frozen gas-sweep bundle exactly. Otherwise capital is
    ``capital_usd / numeraire_usd_price`` and gas is ``gas_frac * capital``.

    WETH's USD price is computed once, lazily, and cached.
    """

    @classmethod
    def from_values(
        cls,
        *,
        capital_usd: float = 10_000.0,
        gas_frac: float = 0.0,
        capital: Optional[float] = None,
        rebalance_gas_cost: Optional[float] = None,
        start: str,
        end: str,
        data_dir: Optional[Path] = None,
        granularity: str = "hour",
    ) -> "CapitalResolver":
        """Build a resolver from plain values (CLI-style names), no argparse.

        ``capital`` / ``rebalance_gas_cost`` are the token1 overrides; leave them
        ``None`` to resolve from ``capital_usd`` + ``gas_frac`` per pool.
        """
        return cls(
            capital_usd=capital_usd,
            gas_frac=gas_frac,
            capital_override=capital,
            gas_override=rebalance_gas_cost,
            start=start,
            end=end,
            data_dir=data_dir,
            granularity=granularity,
        )

    def __init__(
        self,
        *,
        capital_usd: float = 10_000.0,
        gas_frac: float = 0.0,
        capital_override: Optional[float] = None,
        gas_override: Optional[float] = None,
        start: str,
        end: str,
        data_dir: Optional[Path] = None,
        granularity: str = "hour",
    ) -> None:
        self.capital_usd = capital_usd
        self.gas_frac = gas_frac
        self.capital_override = capital_override
        self.gas_override = gas_override
        self.start = start
        self.end = end
        self.data_dir = data_dir
        self.granularity = granularity
        self._weth_usd: Optional[float] = None

    def _weth_usd_price(self) -> float:
        if self._weth_usd is None:
            self._weth_usd = _median_close(
                WETH_PRICE_POOL, self.start, self.end, self.data_dir, self.granularity
            )
        return self._weth_usd

    def numeraire_usd_price(self, numeraire: str) -> tuple:
        """Return ``(usd_price, source_description)`` for a numeraire symbol."""
        if numeraire in STABLE_NUMERAIRES:
            return 1.0, "stablecoin numeraire (pegged $1)"
        if numeraire == "WETH":
            return self._weth_usd_price(), (
                "median {} price_close over [{}, {})".format(WETH_PRICE_POOL, self.start, self.end)
            )
        raise ValueError(
            "cannot price numeraire {!r}; extend STABLE_NUMERAIRES or add a reference "
            "pool in experiments/_capital.py".format(numeraire)
        )

    def resolve(self, pool_key: str) -> PoolCapital:
        numeraire = get_pool(pool_key).token1
        if self.capital_override is not None:
            usd_price, source = None, "token1 override (--capital)"
            capital = self.capital_override
            capital_usd = None
        else:
            usd_price, source = self.numeraire_usd_price(numeraire)
            capital = self.capital_usd / usd_price
            capital_usd = self.capital_usd
        gas = self.gas_override if self.gas_override is not None else self.gas_frac * capital
        return PoolCapital(
            pool_key=pool_key,
            numeraire=numeraire,
            numeraire_usd_price=usd_price,
            capital_usd=capital_usd,
            initial_capital=capital,
            gas_frac=(None if self.gas_override is not None else self.gas_frac),
            rebalance_gas_cost=gas,
            price_source=source,
        )
