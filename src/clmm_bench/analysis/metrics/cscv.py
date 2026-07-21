"""Probability of Backtest Overfitting via Combinatorially-Symmetric Cross-Validation.

Implements the CSCV procedure of Bailey, Borwein, Lopez de Prado & Zhu (2017),
"The Probability of Backtest Overfitting", *Journal of Computational Finance*
20(4). Pure standard library -- no NumPy/SciPy -- so it stays inside the
framework's stdlib-only core.

The idea in one paragraph. Given a performance matrix ``M`` with one row per
observation (a disjoint time sub-period) and one column per strategy config, split
the rows into ``S`` disjoint blocks. For every way of choosing ``S/2`` blocks as the
*in-sample* set ``J`` (its complement being the *out-of-sample* set ``J-bar``),
pick the config that is best in ``J`` and ask where it ranks out-of-sample. If the
in-sample winner is, on average, no better than a coin toss out-of-sample, the
backtest selection procedure is overfit. Formally, with ``omega`` the relative OOS
rank of the in-sample-best config and ``lambda = logit(omega)``, the **Probability
of Backtest Overfitting** is ``PBO = P[lambda <= 0]`` -- the share of splits where
the in-sample winner lands at or below the OOS median.

This measures overfitting of the *selection procedure* (the grid search): are the
reported LP-strategy rankings artefacts of in-sample optimisation?
"""

from dataclasses import dataclass
from itertools import combinations
from math import log
from typing import List, Sequence, Tuple


def market_neutral(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    """Subtract each row's cross-config mean -- removes the shared price factor."""
    neutral = []
    for row in matrix:
        bar_mean = sum(row) / len(row)
        neutral.append([value - bar_mean for value in row])
    return neutral


@dataclass(frozen=True)
class PBOResult:
    """Outcome of a CSCV run.

    Attributes
    ----------
    pbo:
        Probability of Backtest Overfitting -- the fraction of *non-degenerate*
        combinatorial splits whose in-sample-best config is strictly below the
        out-of-sample median (``lambda < 0``, Bailey et al.'s strict definition).
        ``0.0`` means the selection transfers perfectly; ``~0.5`` is no better
        than chance; ``1.0`` is pathological overfitting.
    n_configs, n_splits, n_combinations:
        Number of configs (matrix columns), disjoint blocks the rows were cut
        into, and combinatorial train/test splits evaluated (``C(n_splits,
        n_splits/2)``).
    n_degenerate:
        Splits excluded from ``pbo`` because the in-sample or out-of-sample
        scores were constant across configs (no ranking information -- an
        undefined split, not an overfit one).
    logits:
        ``lambda`` for every split, in split order (degenerate splits included,
        so the distribution plot is complete).
    is_performance, oos_performance:
        The in-sample-best config's in-sample and out-of-sample performance for
        every split (the raw material for the degradation scatter).
    prob_oos_loss:
        Fraction of splits where the in-sample-best config had negative
        out-of-sample performance -- the probability the chosen strategy loses
        money OOS. Note: this is a *level* statistic and is beta-contaminated in
        a pooled-price setting; net returns of a benchmark before reading it.
    degradation_slope:
        OLS slope of ``oos_performance`` on ``is_performance`` across splits.
        Warning: with the ``"mean"`` statistic and equal-sized complementary
        blocks this is pinned near ``-|train|/|test|`` by an arithmetic identity
        (the in/out sums are complementary), so it is *not* an economic signal
        there -- interpret it only under the ``"sharpe"`` statistic.
    """

    pbo: float
    n_configs: int
    n_splits: int
    n_combinations: int
    n_degenerate: int
    logits: Tuple[float, ...]
    is_performance: Tuple[float, ...]
    oos_performance: Tuple[float, ...]
    prob_oos_loss: float
    degradation_slope: float


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _sharpe(xs: Sequence[float]) -> float:
    """Sample Sharpe (mean / sample-std) of the block values; 0 if undefined.

    Deliberately not :func:`clmm_bench.analysis.metrics.per_observation_sharpe`,
    which divides by the *population* std. Substituting it here would shift every
    reported PBO value.
    """
    if len(xs) < 2:
        return 0.0
    mean = _mean(xs)
    variance = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    if variance <= 0.0:
        return 0.0
    return mean / variance ** 0.5


STATISTICS: dict = {"mean": _mean, "sharpe": _sharpe}


def _contiguous_blocks(n_rows: int, n_splits: int) -> List[List[int]]:
    """Cut ``range(n_rows)`` into ``n_splits`` contiguous, near-equal blocks."""
    base, extra = divmod(n_rows, n_splits)
    blocks: List[List[int]] = []
    start = 0
    for block_index in range(n_splits):
        length = base + (1 if block_index < extra else 0)
        blocks.append(list(range(start, start + length)))
        start += length
    return blocks


def _average_rank(values: Sequence[float], index: int) -> float:
    """Average rank (1 = worst) of ``values[index]`` among ``values``, ties shared."""
    target = values[index]
    less = sum(1 for value in values if value < target)
    equal = sum(1 for value in values if value == target)
    # Ranks for the tied group are (less+1) .. (less+equal); their average is:
    return less + (equal + 1) / 2.0


def _ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope of ``ys`` on ``xs``; 0 when ``xs`` has no spread."""
    x_mean = _mean(xs)
    y_mean = _mean(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0.0:
        return 0.0
    return sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom


def pbo(
    matrix: Sequence[Sequence[float]],
    n_splits: int = 16,
    statistic: str = "mean",
) -> PBOResult:
    """Compute the Probability of Backtest Overfitting via CSCV.

    Parameters
    ----------
    matrix:
        Performance matrix with one row per observation (disjoint time
        sub-period) and one column per strategy config. ``matrix[t][n]`` is the
        performance (e.g. period return) of config ``n`` in sub-period ``t``.
        All rows must have the same length.
    n_splits:
        Number of disjoint blocks ``S`` (must be even and ``2 <= S <= n_rows``).
        Rows are cut into ``S`` contiguous blocks and every choice of ``S/2``
        blocks as the in-sample set is evaluated (``C(S, S/2)`` splits).
    statistic:
        How a config's performance is aggregated over a set of rows -- ``"mean"``
        (default, mean period return) or ``"sharpe"`` (mean / sample-std).

    Returns
    -------
    PBOResult
    """
    rows = [list(row) for row in matrix]
    if not rows:
        raise ValueError("matrix must have at least one row")
    n_configs = len(rows[0])
    if n_configs < 2:
        raise ValueError("need at least 2 configs (matrix columns) to rank")
    if any(len(row) != n_configs for row in rows):
        raise ValueError("all matrix rows must have the same length")
    n_rows = len(rows)
    if n_splits < 2 or n_splits % 2 != 0:
        raise ValueError("n_splits must be an even integer >= 2")
    if n_splits > n_rows:
        raise ValueError("n_splits cannot exceed the number of rows ({})".format(n_rows))
    if statistic not in STATISTICS:
        raise ValueError("statistic must be one of {}".format(sorted(STATISTICS)))
    blocks = _contiguous_blocks(n_rows, n_splits)
    all_block_ids = range(n_splits)

    # Per-block sufficient statistics (count, sum, sum-of-squares per config). A
    # train/test set is always a union of whole blocks, so mean and Sharpe over
    # any split are assembled from these in O(blocks x configs) -- avoiding an
    # O(rows) re-scan for each of the C(S, S/2) splits.
    block_count: List[int] = []
    block_sum: List[List[float]] = []
    block_sumsq: List[List[float]] = []
    for block in blocks:
        totals = [0.0] * n_configs
        squares = [0.0] * n_configs
        for t in block:
            row = rows[t]
            for n in range(n_configs):
                value = row[n]
                totals[n] += value
                squares[n] += value * value
        block_count.append(len(block))
        block_sum.append(totals)
        block_sumsq.append(squares)

    use_sharpe = statistic == "sharpe"

    def performance(block_ids: Sequence[int]) -> List[float]:
        """Aggregate every config over a set of blocks from sufficient statistics."""
        count = sum(block_count[b] for b in block_ids)
        scores = [0.0] * n_configs
        for n in range(n_configs):
            total = sum(block_sum[b][n] for b in block_ids)
            mean = total / count
            if not use_sharpe:
                scores[n] = mean
                continue
            if count < 2:
                scores[n] = 0.0
                continue
            sumsq = sum(block_sumsq[b][n] for b in block_ids)
            variance = (sumsq - total * total / count) / (count - 1)
            scores[n] = mean / variance ** 0.5 if variance > 0.0 else 0.0
        return scores

    logits: List[float] = []
    is_perf: List[float] = []
    oos_perf: List[float] = []
    oos_losses = 0
    overfit = 0
    valid = 0
    degenerate = 0

    # Enumerate every choice of S/2 blocks as the in-sample set. This visits both
    # a partition and its complement as separate splits -- that is Bailey et al.'s
    # intended combinatorial symmetry (giving a null-symmetric logit distribution),
    # not double counting; n_combinations == C(S, S/2).
    for train_blocks in combinations(all_block_ids, n_splits // 2):
        train_set = set(train_blocks)
        test_blocks = [b for b in all_block_ids if b not in train_set]

        train_scores = performance(train_blocks)
        test_scores = performance(test_blocks)

        # In-sample-best config (deterministic tie-break: lowest index).
        best = max(range(n_configs), key=lambda n: train_scores[n])
        rank = _average_rank(test_scores, best)  # 1 = worst, n_configs = best
        omega = rank / (n_configs + 1)           # in (0, 1)
        lam = log(omega / (1.0 - omega))
        logits.append(lam)
        is_perf.append(train_scores[best])
        oos_perf.append(test_scores[best])
        if test_scores[best] < 0.0:
            oos_losses += 1

        # A split with no cross-config spread in-sample or out-of-sample carries
        # no ranking information -- it is undefined, not overfit, so exclude it.
        if min(train_scores) == max(train_scores) or min(test_scores) == max(test_scores):
            degenerate += 1
            continue
        valid += 1
        if lam < 0.0:  # strictly below the OOS median
            overfit += 1

    n_combinations = len(logits)
    return PBOResult(
        pbo=overfit / valid if valid else 0.0,
        n_configs=n_configs,
        n_splits=n_splits,
        n_combinations=n_combinations,
        n_degenerate=degenerate,
        logits=tuple(logits),
        is_performance=tuple(is_perf),
        oos_performance=tuple(oos_perf),
        prob_oos_loss=oos_losses / n_combinations,
        degradation_slope=_ols_slope(is_perf, oos_perf),
    )
