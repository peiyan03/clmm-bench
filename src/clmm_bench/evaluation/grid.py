"""Strategy parameter grids for optimisation experiments."""

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence, Tuple

from ..strategies import ResetStrategy, Strategy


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
