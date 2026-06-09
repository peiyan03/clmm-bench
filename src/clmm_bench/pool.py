"""
Minimal Pool descriptor.

For the current benchmark a pool is its fee tier plus token labels. Additional
pool mechanics should be added only when an experiment requires them.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Pool:
    """
    Static description of a CLMM pool.

    Attributes
    ----------
    fee_tier:
        Swap fee as a fraction, e.g. ``0.0005`` for the 0.05% pool or ``0.003``
        for the 0.30% pool.
    token0, token1:
        Human-readable token symbols, used for reporting only.
    """

    fee_tier: float
    token0: str = "TOKEN0"
    token1: str = "TOKEN1"

    def __post_init__(self) -> None:
        """Reject fee tiers outside the valid fractional range."""
        if not math.isfinite(self.fee_tier) or not 0.0 <= self.fee_tier < 1.0:
            raise ValueError("fee_tier must lie in [0, 1)")
