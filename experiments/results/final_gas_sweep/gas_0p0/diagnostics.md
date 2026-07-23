# Ranking stability diagnostics

| pool | folds | mean_spearman | median_spearman | min | max | worst_fold | best_fold | degenerate_folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dai_usdc_001` | 27 | 0.8775 | 1.0000 | 0.6326 | 1.0000 | 17 | 1 | 0 |
| `usdc_weth_005` | 27 | 0.1230 | 0.1681 | -0.6848 | 0.6841 | 27 | 25 | 0 |
| `usdc_weth_030` | 27 | 0.5720 | 0.5437 | 0.1203 | 0.9223 | 2 | 27 | 0 |
| `wbtc_weth_005` | 27 | 0.3067 | 0.2993 | -0.3182 | 0.8822 | 22 | 5 | 0 |
| `wsteth_weth_001` | 27 | 0.5746 | 0.9951 | -0.9868 | 0.9991 | 1 | 23 | 0 |

Interpretation: Spearman near 1 means in-sample config ranking is similar to test ranking; near 0 means weak ranking transfer; negative means the ranking reverses out-of-sample.

`mean_spearman`/`median_spearman`/`min`/`max` are computed over the non-degenerate folds only; `degenerate_folds` counts folds whose train- or test-return vector was constant across the grid (undefined Spearman, excluded from the aggregates).