# Ranking stability diagnostics

| pool | folds | mean_spearman | median_spearman | min | max | worst_fold | best_fold | degenerate_folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dai_usdc_001` | 27 | 0.8775 | 1.0000 | 0.6326 | 1.0000 | 17 | 1 | 0 |
| `usdc_weth_005` | 27 | 0.6318 | 0.6459 | 0.1546 | 0.8702 | 2 | 25 | 0 |
| `usdc_weth_030` | 27 | 0.7291 | 0.7462 | 0.2889 | 0.9392 | 2 | 27 | 0 |
| `wbtc_weth_005` | 27 | 0.6164 | 0.5917 | 0.2558 | 0.9408 | 27 | 5 | 0 |
| `wsteth_weth_001` | 27 | 0.5267 | 0.7795 | -0.9893 | 0.9991 | 1 | 17 | 0 |

Interpretation: Spearman near 1 means in-sample config ranking is similar to test ranking; near 0 means weak ranking transfer; negative means the ranking reverses out-of-sample.

`mean_spearman`/`median_spearman`/`min`/`max` are computed over the non-degenerate folds only; `degenerate_folds` counts folds whose train- or test-return vector was constant across the grid (undefined Spearman, excluded from the aggregates).