"""Per-pool Deflated Sharpe Ratio driver for the grid's max-Sharpe winner."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .._progress import emit as _emit
from ...metrics import (
    compound_return as _cumulative_return,
    deflated_sharpe_ratio,
    effective_n,
    lag1_autocorrelation,
    per_observation_sharpe,
)
from ...metrics.deflated_sharpe import DSRResult
from ..selection import daily_return_matrix


@dataclass(frozen=True)
class PoolDSR:
    """Deflated-Sharpe outcome for one pool's grid winner.

    The winner is the maximum-Sharpe config (the quantity DSR deflates), which may
    differ from the maximum-return config the walk-forward selects on; both names
    are recorded. ``result`` is the DSR at the nominal ``N`` trials;
    ``dsr_effective_n`` re-computes it at an *effective* trial count that discounts
    the strong collinearity of the 30 shared-price-path configs.
    """

    pool_key: str
    selected_config: str
    return_winner_config: str
    total_return: float
    effective_n: float
    dsr_effective_n: float
    lag1_autocorr: float
    result: DSRResult


def run_pool_dsr(
    pool_key: str,
    start: str = "2023-07-01T00:00:00Z",
    end: str = "2026-06-01T00:00:00Z",
    data_dir: Optional[Path] = None,
    granularity: str = "hour",
    quick: bool = False,
    initial_capital: float = 10_000.0,
    rebalance_gas_cost: float = 0.0,
    matrix=None,
    config_names=None,
    progress: Optional[Callable[[str], None]] = None,
) -> PoolDSR:
    """Compute the Deflated Sharpe Ratio for one pool's max-Sharpe config.

    Pass a precomputed ``matrix``/``config_names`` (from ``daily_return_matrix``) to share
    the dense grid with the PBO pass instead of rebuilding it.
    """
    if matrix is None:
        _emit(progress, "  building daily return matrix...")
        matrix, config_names = daily_return_matrix(
            pool_key, start=start, end=end, data_dir=data_dir,
            granularity=granularity, quick=quick,
            initial_capital=initial_capital,
            rebalance_gas_cost=rebalance_gas_cost,
        )
    n_configs = len(config_names)
    series = [[matrix[t][n] for t in range(len(matrix))] for n in range(n_configs)]
    trial_sharpes = [per_observation_sharpe(s) for s in series]
    cumulative = [_cumulative_return(s) for s in series]

    # Deflate the metric that was optimised over: the maximum Sharpe (Bailey).
    selected = max(range(n_configs), key=lambda n: trial_sharpes[n])
    return_winner = max(range(n_configs), key=lambda n: cumulative[n])
    n_eff = effective_n(series)
    result = deflated_sharpe_ratio(series[selected], trial_sharpes)
    # The expected-max bar needs >= 2 trials; below that the correction is
    # negligible anyway, so clamp for the formula while reporting the true N_eff.
    result_eff = deflated_sharpe_ratio(series[selected], trial_sharpes, n_trials=max(2.0, n_eff))
    return PoolDSR(
        pool_key=pool_key,
        selected_config=config_names[selected],
        return_winner_config=config_names[return_winner],
        total_return=cumulative[selected],
        effective_n=n_eff,
        dsr_effective_n=result_eff.dsr,
        lag1_autocorr=lag1_autocorrelation(series[selected]),
        result=result,
    )
