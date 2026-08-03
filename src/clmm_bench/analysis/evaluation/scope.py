"""Study scope: which pools and window the parameter-selection audit runs over.

Kept in the library (alongside the reset grid in :mod:`grid`) so every runner --
evaluation, PBO, DSR, regime/PL -- shares one definition of "the study" rather than
re-hardcoding it. These are deliberately study-specific values, not framework
defaults; a different study would override them at the runner's CLI.
"""

# The five main study pools (fee-tier axis + volatility ladder). See
# ``clmm_bench.data.pools`` for each pool's selection rationale.
MAIN_STUDY_POOLS = (
    "dai_usdc_001",
    "usdc_weth_005",
    "usdc_weth_030",
    "wbtc_weth_005",
    "wsteth_weth_001",
)

# Registered but excluded from the main study (sparse in the early/training months);
# kept only as evidence for the documented exclusion decision.
SPARSE_POOL = "usdc_weth_001"

# The analysis window (UTC, inclusive start / exclusive end).
STUDY_START = "2023-07-01T00:00:00Z"
STUDY_END = "2026-06-01T00:00:00Z"
