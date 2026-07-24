"""Impermanent (divergence) loss relative to holding the initial deposit."""

from typing import Sequence

from ...system.engine import StepRecord


def impermanent_loss(records: Sequence[StepRecord]) -> float:
    """Impermanent loss: LP principal versus holding the initial deposit.
    
    LP principal (excl. fees) vs HODL: ``position_value / hodl_value - 1``.

    The classic passive measure (negative = loss). For active strategies it also
    absorbs realised divergence and rebalance effects, 
    see :func:`~clmm_bench.analysis.metrics.pnl_decomposition` for a more complete
    PnL breakdown.
    """
    if not records:
        return 0.0
    last = records[-1]
    if last.hodl_value == 0:
        return 0.0
    return last.position_value / last.hodl_value - 1.0
