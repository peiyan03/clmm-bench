# Ranking stability diagnostics

| pool | folds | mean_spearman | median_spearman | min | max | worst_fold | best_fold | degenerate_folds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dai_usdc_001` | 27 | 0.8775 | 1.0000 | 0.6326 | 1.0000 | 17 | 1 | 0 |
| `usdc_weth_005` | 27 | 0.7331 | 0.7689 | 0.3910 | 0.9075 | 2 | 25 | 0 |
| `usdc_weth_030` | 27 | 0.7955 | 0.8174 | 0.4304 | 0.9480 | 2 | 27 | 0 |
| `wbtc_weth_005` | 27 | 0.7049 | 0.6955 | 0.3288 | 0.9568 | 27 | 5 | 0 |
| `wsteth_weth_001` | 27 | 0.5034 | 0.6462 | -0.9874 | 0.9991 | 2 | 23 | 0 |

Interpretation: Spearman near 1 means in-sample config ranking is similar to test ranking; near 0 means weak ranking transfer; negative means the ranking reverses out-of-sample.

`mean_spearman`/`median_spearman`/`min`/`max` are computed over the non-degenerate folds only; `degenerate_folds` counts folds whose train- or test-return vector was constant across the grid (undefined Spearman, excluded from the aggregates).