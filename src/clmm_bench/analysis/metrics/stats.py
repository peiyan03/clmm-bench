"""Small statistics helpers: Pearson correlation and normal CDF/quantile."""

import math
from statistics import NormalDist
from typing import List, Sequence


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson correlation of two equal-length series; ``0.0`` on degenerate input.

    Degenerate = fewer than two points, or a zero-variance series (either side).
    """
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs)
    sy = sum((y - my) ** 2 for y in ys)
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) ** 0.5


def compound_return(daily: Sequence[float]) -> float:
    """Compound a return series into a total return."""
    growth = 1.0
    for r in daily:
        growth *= 1.0 + r
    return growth - 1.0


def lag1_autocorrelation(returns: Sequence[float]) -> float:
    """Lag-1 autocorrelation of a return series (0 if undefined)."""
    n = len(returns)
    if n < 3:
        return 0.0
    mean = sum(returns) / n
    denom = sum((r - mean) ** 2 for r in returns)
    if denom == 0.0:
        return 0.0
    num = sum((returns[i] - mean) * (returns[i - 1] - mean) for i in range(1, n))
    return num / denom


def average_ranks(values: Sequence[float], higher_is_better: bool = True) -> List[float]:
    """Return average ranks for ``values``; rank 1 is best."""
    sign = -1 if higher_is_better else 1
    ordered = sorted(enumerate(values), key=lambda item: (sign * item[1], item[0]))
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        value = ordered[index][1]
        while end < len(ordered) and ordered[end][1] == value:
            end += 1
        avg_rank = (index + 1 + end) / 2
        for original_index, _value in ordered[index:end]:
            ranks[original_index] = avg_rank
        index = end
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float], higher_is_better: bool = True) -> float:
    """Spearman rank correlation using average ranks for ties."""
    return pearson(
        average_ranks(xs, higher_is_better=higher_is_better),
        average_ranks(ys, higher_is_better=higher_is_better),
    )


def corr_pvalue(r: float, n: int) -> float:
    """Two-sided p-value for a Pearson r via the Fisher z-transform."""
    if n < 4 or abs(r) >= 1.0:
        return float("nan")
    z = math.atanh(r) * math.sqrt(n - 3)
    return 2.0 * (1.0 - NormalDist().cdf(abs(z)))


def partial_correlation(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> float:
    """Partial correlation of x and y controlling for z.

    Clamps ``(1 - r^2)`` at 0 so near-perfect collinearity cannot make the sqrt
    raise; an undefined denominator returns 0.
    """
    rxy, rxz, ryz = pearson(x, y), pearson(x, z), pearson(y, z)
    denom = math.sqrt(max(0.0, (1.0 - rxz ** 2) * (1.0 - ryz ** 2)))
    if denom == 0.0:
        return 0.0
    return (rxy - rxz * ryz) / denom
