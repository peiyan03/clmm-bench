"""Text/Markdown tables for dissertation-ready results (standard library only).

Presents :mod:`clmm_bench.analysis.evaluation` output. Plots (matplotlib) live in
:mod:`clmm_bench.analysis.reporting.plots` behind the optional ``[plot]`` extra; tables
need no third-party dependency.
"""

from typing import Sequence

from ..evaluation.comparison import StrategyResult

# (row label, accessor) in report order -- leads with total_return (the honest
# headline; see decision D-012), then the rest of the panel.
_ROWS = (
    ("bars", lambda r: r.bars),
    ("total_return", lambda r: r.total_return),
    ("fee_income", lambda r: r.fee_income),
    ("impermanent_loss", lambda r: r.impermanent_loss),
    ("capital_efficiency", lambda r: r.capital_efficiency),
    ("time_in_range", lambda r: r.time_in_range),
    ("out_of_range_time", lambda r: r.out_of_range_time),
    ("rebalance_count", lambda r: r.rebalance_count),
    ("rebalance_freq_per_yr", lambda r: r.rebalance_frequency),
    ("rebalance_costs", lambda r: r.rebalance_costs),
    ("volatility", lambda r: r.volatility),
    ("sharpe_ratio", lambda r: r.sharpe_ratio),
    ("sortino_ratio", lambda r: r.sortino_ratio),
    ("max_drawdown", lambda r: r.max_drawdown),
    ("divergence_loss", lambda r: r.pnl.divergence_loss),
)


def _fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def comparison_table(results: Sequence[StrategyResult]) -> str:
    """Render a strategy comparison as a Markdown table.

    Metrics are rows and strategies are columns; floats are shown at 4 decimal
    places (dissertation convention). Monetary values are in token1 units;
    returns and other fractions are decimals.
    """
    if not results:
        return "(no results)"
    headers = ["metric"] + [r.name for r in results]
    body = [[label] + [_fmt(get(r)) for r in results] for label, get in _ROWS]
    widths = [
        max(len(headers[c]), *(len(row[c]) for row in body)) for c in range(len(headers))
    ]

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    separator = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    return "\n".join([line(headers), separator] + [line(row) for row in body])
