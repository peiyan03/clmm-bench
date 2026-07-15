# Ranking stability diagnostics

| pool | folds | mean_spearman | median_spearman | min | max | worst_fold | best_fold | degenerate_folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dai_usdc_001` | 27 | 0.3503 | 0.2571 | -0.6571 | 1.0000 | 1 | 2 | 0 |
| `usdc_weth_005` | 27 | 0.5698 | 0.5951 | -0.0996 | 0.8960 | 2 | 20 | 0 |
| `usdc_weth_030` | 27 | 0.6790 | 0.7790 | -0.4241 | 0.9607 | 20 | 26 | 0 |
| `wbtc_weth_005` | 27 | 0.9120 | 0.9277 | 0.7581 | 0.9964 | 26 | 4 | 0 |
| `wsteth_weth_001` | 27 | 0.5069 | 0.4983 | -0.1844 | 0.9319 | 1 | 21 | 0 |

Interpretation: Spearman near 1 means in-sample config ranking is similar to test ranking; near 0 means weak ranking transfer; negative means the ranking reverses out-of-sample.

`mean_spearman`/`median_spearman`/`min`/`max` are computed over the non-degenerate folds only; `degenerate_folds` counts folds whose train- or test-return vector was constant across the grid (undefined Spearman, excluded from the aggregates).