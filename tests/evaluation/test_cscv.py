"""Tests for the CSCV / Probability of Backtest Overfitting implementation."""

import random

import pytest

from clmm_bench.analysis.evaluation.cscv import _average_rank, _contiguous_blocks, pbo


def test_robust_matrix_has_zero_pbo():
    """Constant per-config performance -> in-sample winner is always OOS winner."""
    # config n has performance (n + 1) in every sub-period; config N-1 always wins.
    matrix = [[n + 1 for n in range(8)] for _ in range(6)]

    result = pbo(matrix, n_splits=6)

    assert result.pbo == 0.0
    assert all(lam > 0.0 for lam in result.logits)
    assert result.n_combinations == 20  # C(6, 3)


def test_perfectly_overfit_matrix_has_unit_pbo():
    """Sign-flipped blocks: the in-sample winner is always the OOS loser.

    Blocks 0-2 carry sign +1, blocks 3-5 sign -1; performance is sign * (n + 1).
    With 3 positive and 3 negative blocks, any 3-block train set is never
    sign-balanced, so the in-sample-best is unambiguous and, because the test set
    is the sign-complement, it is the out-of-sample worst -- every split overfits.
    """
    signs = [1, 1, 1, -1, -1, -1]
    matrix = [[signs[b] * (n + 1) for n in range(8)] for b in range(6)]

    result = pbo(matrix, n_splits=6)

    assert result.pbo == 1.0
    assert all(lam < 0.0 for lam in result.logits)
    assert result.degradation_slope < 0.0  # OOS falls as IS rises


def test_pure_noise_matrix_is_mid_range():
    """Independent noise columns -> selection carries no real edge OOS.

    Pure noise lands PBO in the middle of the range rather than at either
    extreme. It is not exactly 0.5: with disjoint train/test blocks each column's
    train and test means are negatively correlated through the column's fixed
    total, a known finite-sample CSCV bias that nudges PBO off 0.5. The point of
    this test is that noise is neither the 0.0 (robust) nor 1.0 (overfit) case.
    """
    rng = random.Random(20260715)
    matrix = [[rng.gauss(0.0, 1.0) for _ in range(12)] for _ in range(16)]

    result = pbo(matrix, n_splits=16)

    assert 0.15 < result.pbo < 0.85


def test_contiguous_blocks_partition_all_rows_evenly():
    blocks = _contiguous_blocks(10, 4)

    assert [len(b) for b in blocks] == [3, 3, 2, 2]
    assert [t for block in blocks for t in block] == list(range(10))


def test_average_rank_shares_ties():
    # values sorted ascending: 1(rank1), 2&2(ranks 2,3 -> avg 2.5), 4(rank4)
    values = [4.0, 1.0, 2.0, 2.0]
    assert _average_rank(values, 1) == 1.0          # the 1.0 is worst
    assert _average_rank(values, 0) == 4.0          # the 4.0 is best
    assert _average_rank(values, 2) == 2.5          # tied middle
    assert _average_rank(values, 3) == 2.5


def test_sharpe_statistic_runs_and_ranks():
    """The 'sharpe' aggregation path is exercised; all-constant columns degenerate."""
    matrix = [[n + 1 for n in range(6)] for _ in range(8)]  # constant per config
    result = pbo(matrix, n_splits=4, statistic="sharpe")
    # Constant columns -> zero variance -> sharpe 0 for every config -> every split
    # is a tie with no ranking information: excluded, not counted as overfit.
    assert result.n_degenerate == result.n_combinations
    assert result.pbo == 0.0


def test_strict_lambda_convention_and_degenerate_accounting():
    """Non-degenerate robust matrix: winner always above median -> zero overfit."""
    matrix = [[n + 1 for n in range(8)] for _ in range(6)]
    result = pbo(matrix, n_splits=6)
    assert result.n_degenerate == 0
    assert result.pbo == 0.0


@pytest.mark.parametrize("bad_splits", [3, 0, 20])
def test_invalid_n_splits_raise(bad_splits):
    matrix = [[1.0, 2.0], [2.0, 1.0], [1.0, 2.0], [2.0, 1.0]]
    with pytest.raises(ValueError):
        pbo(matrix, n_splits=bad_splits)


def test_single_config_matrix_raises():
    with pytest.raises(ValueError):
        pbo([[1.0], [2.0]], n_splits=2)
