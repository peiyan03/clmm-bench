"""PnL decomposition: split an LP run's wealth change into its economic parts.

The home for realised loss-attribution measures. Future LVR / Predictable-Loss
metrics will live here alongside :func:`pnl_decomposition`.
"""

from dataclasses import dataclass
from typing import Sequence

from ...system.engine import StepRecord
from .activity import rebalance_costs


@dataclass(frozen=True)
class PnLDecomposition:
    """Additive breakdown of an LP run's wealth change (token1 units, except net).

    Reconciliation (all in token1): ``fee_income + divergence_loss -
    rebalance_costs`` equals the total wealth change ``final total_value -
    initial_capital``, and ``net_return`` is that change over ``initial_capital``.

    Attributes
    ----------
    fee_income:
        Cumulative fees earned (positive).
    divergence_loss:
        Signed price/impermanent-loss effect on the principal (negative = loss),
        isolated by adding rebalance costs back to the principal change.
    rebalance_costs:
        Total transaction costs charged (positive magnitude; a negative
        contribution to wealth).
    net_return:
        Overall total return as a fraction of initial capital.
    """

    fee_income: float
    divergence_loss: float
    rebalance_costs: float
    net_return: float


def pnl_decomposition(records: Sequence[StepRecord], initial_capital: float) -> PnLDecomposition:
    """Decompose the run's PnL into fees, divergence loss, and rebalance costs.

    The honest way to report an active strategy: a large negative
    :func:`~clmm_bench.analysis.metrics.impermanent_loss` can sit alongside a positive
    :func:`~clmm_bench.analysis.metrics.total_return` once fees are counted. The endpoint
    ``divergence_loss`` equals the cumulative per-step realised divergence
    (telescoping). Grounded in the LP wealth decompositions of Evans (2021) and
    Cartea et al. (2024).
    """
    if not records or initial_capital <= 0:
        return PnLDecomposition(0.0, 0.0, 0.0, 0.0)
    last = records[-1]
    costs = rebalance_costs(records)
    principal_change = last.position_value - initial_capital
    divergence = principal_change + costs  # add costs back to isolate the price effect
    return PnLDecomposition(
        fee_income=last.accrued_fees,
        divergence_loss=divergence,
        rebalance_costs=costs,
        net_return=last.total_value / initial_capital - 1.0,
    )
