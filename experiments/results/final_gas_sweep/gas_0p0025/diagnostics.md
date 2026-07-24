# Ranking stability diagnostics

| pool | folds | mean_spearman | median_spearman | min | max | worst_fold | best_fold | degenerate_folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dai_usdc_001` | 27 | 0.8775 | 1.0000 | 0.6326 | 1.0000 | 17 | 1 | 0 |
| `usdc_weth_005` | 27 | 0.8369 | 0.8576 | 0.6557 | 0.9383 | 2 | 25 | 0 |
| `usdc_weth_030` | 27 | 0.8791 | 0.8847 | 0.6981 | 0.9698 | 6 | 25 | 0 |
| `wbtc_weth_005` | 27 | 0.7880 | 0.8111 | 0.4995 | 0.9705 | 27 | 5 | 0 |
| `wsteth_weth_001` | 27 | 0.5243 | 0.7606 | -0.8330 | 0.9561 | 2 | 7 | 0 |

Interpretation: Spearman near 1 means in-sample config ranking is similar to test ranking; near 0 means weak ranking transfer; negative means the ranking reverses out-of-sample.

`mean_spearman`/`median_spearman`/`min`/`max` are computed over the non-degenerate folds only; `degenerate_folds` counts folds whose train- or test-return vector was constant across the grid (undefined Spearman, excluded from the aggregates).