"""Walking-skeleton demo for CLMM-Bench.

Runs a passive and a reset strategy on the *same* synthetic GBM price path and
prints the headline metrics side by side. This is a smoke test of the end-to-end
pipeline, not a real experiment.

Run from the repository root::

    python experiments/run_skeleton.py
"""

from clmm_bench import (
    Pool,
    PassiveStrategy,
    ResetStrategy,
    SimulationEngine,
    SyntheticGBMSource,
    metrics,
)


def run_one(name: str, strategy, initial_capital: float) -> None:
    """Run one strategy on a fresh (identically seeded) data source and report."""
    # Re-create the source per run so every strategy sees the same price path.
    source = SyntheticGBMSource(s0=2000.0, mu=0.0, sigma=0.02, n_steps=500, seed=42)
    pool = Pool(fee_tier=0.003, token0="ETH", token1="USDC")
    engine = SimulationEngine(
        source,
        strategy,
        pool,
        initial_capital=initial_capital,
        rebalance_cost_pct=0.0005,
    )
    records = engine.run()

    print("\n" + name)
    print("  total return    : {:+.2%}".format(metrics.total_return(records, initial_capital)))
    print("  fee income      : {:,.2f} USDC".format(metrics.fee_income(records)))
    print("  principal vs HODL: {:+.2%}".format(metrics.principal_vs_hodl(records)))
    print("  rebalance costs  : {:,.2f} USDC".format(metrics.rebalance_costs(records)))
    print("  time in range   : {:.1%}".format(metrics.time_in_range(records)))
    print("  rebalances      : {}".format(metrics.rebalance_count(records)))


def main() -> None:
    capital = 10_000.0
    print("CLMM-Bench skeleton  |  initial capital = {:,.0f} USDC".format(capital))
    run_one("Passive (wide, width=0.5)", PassiveStrategy(width=0.5), capital)
    run_one("Reset   (band, width=0.1)", ResetStrategy(width=0.1), capital)


if __name__ == "__main__":
    main()
