"""Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

The Sharpe ratio of the *best* config found by a grid search is upward-biased: the
more parameter combinations you try, the higher the maximum Sharpe you expect to
see even when none has genuine edge. The Deflated Sharpe Ratio (DSR) corrects for
this multiple-testing selection bias, and additionally for the non-normality
(skew, fat tails) of the return series.

DSR is the probability that the observed Sharpe exceeds what selecting the best of
``N`` trials would produce under the null of zero true skill::

    DSR = Phi( (SR - SR0) * sqrt(T - 1)
               / sqrt(1 - skew*SR + ((kurtosis - 1)/4) * SR^2) )

where ``SR`` is the selected config's per-observation Sharpe, ``T`` the number of
return observations, ``skew``/``kurtosis`` its return moments (non-excess kurtosis,
normal = 3), ``Phi`` the standard-normal CDF, and ``SR0`` the *expected maximum*
Sharpe under the null across ``N`` independent trials (Bailey & Lopez de Prado)::

    SR0 = sqrt(Var[SR_n]) * ( (1 - gamma) * Phi^-1(1 - 1/N)
                              + gamma * Phi^-1(1 - 1/(N*e)) )

``gamma`` is the Euler-Mascheroni constant and ``Var[SR_n]`` the variance of the
Sharpe estimates across the ``N`` trials. Pure standard library -- ``Phi`` and
``Phi^-1`` come from :class:`statistics.NormalDist`.

Conventions. All Sharpes here are **per-observation** (not annualised) -- SR, the
trial Sharpes, and the moments must share the same return frequency, because SR
enters the variance term and multiplies ``sqrt(T-1)``. Moments use the biased
(population, divide-by-T) estimators, matching the usual DSR implementations:
``skew = m3 / m2**1.5``, ``kurtosis = m4 / m2**2``.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Sequence, Tuple, Optional

from .stats import pearson

#: Euler-Mascheroni constant.
GAMMA = 0.5772156649015328606

_NORMAL = NormalDist()


def effective_n(series: Sequence[Sequence[float]]) -> float:
    """Effective independent trial count from the configs' mean pairwise correlation.

    ``N_eff = 1 + (N-1)(1 - rho_bar)`` clamped to ``[1, N]``. Highly collinear
    grids (rho_bar -> 1) collapse to ~1 effective trial; independent ones keep N.
    """
    n = len(series)
    if n < 2:
        return float(n)
    corrs = [
        pearson(series[i], series[j])
        for i in range(n) for j in range(i + 1, n)
    ]
    rho_bar = max(0.0, sum(corrs) / len(corrs)) if corrs else 0.0
    return max(1.0, min(float(n), 1.0 + (n - 1) * (1.0 - rho_bar)))


@dataclass(frozen=True)
class DSRResult:
    """Deflated Sharpe Ratio and its inputs (all Sharpes per-observation)."""

    dsr: float
    sharpe: float
    expected_max_sharpe: float
    n_trials: float
    n_obs: int
    skew: float
    kurtosis: float


def return_moments(returns: Sequence[float]) -> Tuple[float, float, float, float]:
    """Return ``(mean, std, skew, kurtosis)`` with biased (divide-by-T) moments.

    ``kurtosis`` is non-excess (a normal distribution gives 3.0). ``std`` is the
    population standard deviation. Raises for fewer than two observations.
    """
    n = len(returns)
    if n < 2:
        raise ValueError("need at least 2 return observations")
    mean = sum(returns) / n
    m2 = sum((r - mean) ** 2 for r in returns) / n
    if m2 <= 0.0:
        return mean, 0.0, 0.0, 0.0
    m3 = sum((r - mean) ** 3 for r in returns) / n
    m4 = sum((r - mean) ** 4 for r in returns) / n
    std = math.sqrt(m2)
    skew = m3 / m2 ** 1.5
    kurtosis = m4 / m2 ** 2
    return mean, std, skew, kurtosis


def per_observation_sharpe(returns: Sequence[float]) -> float:
    """Per-observation Sharpe ``mean/std`` (population std); 0 if undefined."""
    mean, std, _skew, _kurt = return_moments(returns)
    return mean / std if std > 0.0 else 0.0


def _variance(values: Sequence[float]) -> float:
    """Sample variance (divide by N-1); 0 for fewer than two values."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return sum((v - mean) ** 2 for v in values) / (n - 1)


def expected_max_sharpe(n_trials: float, sharpe_variance: float) -> float:
    """Expected maximum per-observation Sharpe under the null across ``n_trials``.

    Uses the Bailey & Lopez de Prado extreme-value approximation. ``n_trials`` may
    be fractional -- an *effective* number of independent trials when the searched
    configs are correlated. Returns 0.0 when the trial Sharpes have no spread
    (nothing was really searched over).
    """
    if n_trials < 2:
        raise ValueError("n_trials must be >= 2")
    if sharpe_variance <= 0.0:
        return 0.0
    scale = math.sqrt(sharpe_variance)
    term_1 = (1.0 - GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    term_2 = GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return scale * (term_1 + term_2)


def deflated_sharpe_ratio(
    returns: Sequence[float],
    sharpe_estimates: Sequence[float],
    n_trials: Optional[float] = None,
) -> DSRResult:
    """Deflated Sharpe Ratio of ``returns`` given the grid's ``sharpe_estimates``.

    Parameters
    ----------
    returns:
        Per-observation return series of the *selected* config (the grid winner).
    sharpe_estimates:
        Per-observation Sharpe of every config searched (including the winner) --
        their variance is the multiple-testing correction. Must have >= 2 entries.
    n_trials:
        Override for the number of trials in the expected-maximum bar. Defaults to
        ``len(sharpe_estimates)``; pass an *effective* trial count (< N) when the
        searched configs are correlated, so ``SR0`` is not over-inflated.
    """
    if len(sharpe_estimates) < 2:
        raise ValueError("need at least 2 trial Sharpe estimates")
    trials = len(sharpe_estimates) if n_trials is None else n_trials
    n_obs = len(returns)
    _mean, std, skew, kurtosis = return_moments(returns)
    sr = _mean / std if std > 0.0 else 0.0
    sr0 = expected_max_sharpe(trials, _variance(sharpe_estimates))

    variance_term = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr * sr
    if variance_term <= 0.0 or n_obs < 2:
        # Degenerate: the Sharpe standard error is undefined. Report the boundary.
        dsr = 1.0 if sr > sr0 else 0.0
    else:
        statistic = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(variance_term)
        dsr = _NORMAL.cdf(statistic)
    return DSRResult(
        dsr=dsr,
        sharpe=sr,
        expected_max_sharpe=sr0,
        n_trials=trials,
        n_obs=n_obs,
        skew=skew,
        kurtosis=kurtosis,
    )
