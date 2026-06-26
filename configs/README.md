# Configs (reserved)

Home for **YAML experiment specifications** — the reproducible-run layer. Each
config will declare one experiment: the data source (synthetic regime or
historical window), the pool, the strategies to compare, capital, costs, and the
metric panel to report. A loader (planned, e.g. `clmm_bench.config`) will turn a
spec into the objects an `experiments/` script runs.

No specs or loader exist yet — this directory only reserves the home and fixes
the intended shape. Sketch of a future spec:

```yaml
# configs/example.yaml  (illustrative — not yet consumed by any code)
name: passive_vs_reset_historical
data:
  kind: historical
  pool: usdc_weth_005
  start: 2023-06-01
  end:   2026-06-01
capital: 10000
rebalance_cost_pct: 0.0005
strategies:
  - {type: passive, width: 0.5}
  - {type: reset,   width: 0.1}
```
