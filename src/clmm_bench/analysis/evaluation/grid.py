"""Strategy parameter grids for optimisation experiments."""

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence, Tuple

from ...system.strategies import ResetStrategy, Strategy

#: The canonical reset-strategy sweep (6 widths x 5 thresholds = 30 configs). Kept
#: here, in the library, so every runner (walk-forward evaluation, PBO) searches
#: the *same* grid -- a PBO computed over a different grid than the one selected on
#: would not describe the same experiment.
DEFAULT_RESET_WIDTHS = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
DEFAULT_RESET_THRESHOLDS = (None, 0.01, 0.02, 0.05, 0.10)
QUICK_RESET_WIDTHS = (0.05, 0.10)
QUICK_RESET_THRESHOLDS = (None, 0.02)


@dataclass(frozen=True)
class StrategyConfig:
    """Named strategy factory plus the parameters that produced it."""

    name: str
    params: Mapping[str, Optional[float]]
    make_strategy: Callable[[], Strategy]


def reset_strategy_grid(
    widths: Sequence[float],
    rebalance_thresholds: Sequence[Optional[float]],
) -> Tuple[StrategyConfig, ...]:
    """Return reset-strategy configs for a ``width x threshold`` sweep."""
    if not widths:
        raise ValueError("widths must not be empty")
    if not rebalance_thresholds:
        raise ValueError("rebalance_thresholds must not be empty")

    configs = []
    for width in widths:
        _validate_width(width)
        for threshold in rebalance_thresholds:
            _validate_threshold(threshold)
            configs.append(
                StrategyConfig(
                    name=_reset_name(width, threshold),
                    params={"width": float(width), "rebalance_threshold": threshold},
                    make_strategy=_reset_factory(float(width), threshold),
                )
            )
    return tuple(configs)


def default_reset_grid(quick: bool = False) -> Tuple[StrategyConfig, ...]:
    """Return the canonical reset-strategy grid shared across all runners."""
    widths = QUICK_RESET_WIDTHS if quick else DEFAULT_RESET_WIDTHS
    thresholds = QUICK_RESET_THRESHOLDS if quick else DEFAULT_RESET_THRESHOLDS
    return reset_strategy_grid(widths, thresholds)


def as_strategy_specs(
    configs: Sequence[StrategyConfig],
) -> Tuple[Tuple[str, Callable[[], Strategy]], ...]:
    """Convert configs to the ``compare_strategies`` input shape."""
    return tuple((config.name, config.make_strategy) for config in configs)


def _reset_factory(width: float, threshold: Optional[float]) -> Callable[[], ResetStrategy]:
    def make_strategy() -> ResetStrategy:
        return ResetStrategy(width=width, rebalance_threshold=threshold)

    return make_strategy


def _reset_name(width: float, threshold: Optional[float]) -> str:
    suffix = "exit" if threshold is None else f"t{_fmt_param(threshold)}"
    return f"reset_w{_fmt_param(width)}_{suffix}"


def _fmt_param(value: float) -> str:
    return f"{value:.3f}"


def _validate_width(width: float) -> None:
    if not 0 < width < 1:
        raise ValueError("widths must contain values in (0, 1)")


def _validate_threshold(threshold: Optional[float]) -> None:
    if threshold is not None and threshold <= 0:
        raise ValueError("rebalance_thresholds must contain positive values or None")
