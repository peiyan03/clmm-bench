"""Per-pool PBO / CSCV driver: mean, Sharpe, and market-neutral Sharpe variants."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .._progress import emit as _emit
from ...metrics.cscv import PBOResult, market_neutral, pbo
from ..selection import daily_return_matrix


@dataclass(frozen=True)
class PoolPBO:
    """The CSCV variants computed for one pool."""

    pool_key: str
    n_obs: int
    n_configs: int
    n_splits: int
    pbo_mean: PBOResult
    pbo_sharpe: PBOResult
    pbo_sharpe_neutral: PBOResult


def run_pool_pbo(
    pool_key: str,
    start: str = "2023-07-01T00:00:00Z",
    end: str = "2026-06-01T00:00:00Z",
    n_splits: int = 16,
    data_dir: Optional[Path] = None,
    granularity: str = "hour",
    quick: bool = False,
    initial_capital: float = 10_000.0,
    rebalance_gas_cost: float = 0.0,
    matrix=None,
    config_names=None,
    progress: Optional[Callable[[str], None]] = None,
) -> PoolPBO:
    """Compute the mean, Sharpe, and market-neutral Sharpe CSCV for one pool.

    Pass a precomputed ``matrix``/``config_names`` (from ``daily_return_matrix``) to
    share the dense grid with the DSR pass instead of rebuilding it.
    """
    if matrix is None:
        _emit(progress, "  building daily return matrix...")
        matrix, config_names = daily_return_matrix(
            pool_key, start=start, end=end, data_dir=data_dir,
            granularity=granularity, quick=quick,
            initial_capital=initial_capital,
            rebalance_gas_cost=rebalance_gas_cost,
        )
    if n_splits > len(matrix):
        raise ValueError(
            "n_splits ({}) exceeds the {} daily observations".format(n_splits, len(matrix))
        )
    neutral = market_neutral(matrix)
    return PoolPBO(
        pool_key=pool_key,
        n_obs=len(matrix),
        n_configs=len(config_names),
        n_splits=n_splits,
        pbo_mean=pbo(matrix, n_splits=n_splits, statistic="mean"),
        pbo_sharpe=pbo(matrix, n_splits=n_splits, statistic="sharpe"),
        pbo_sharpe_neutral=pbo(neutral, n_splits=n_splits, statistic="sharpe"),
    )
