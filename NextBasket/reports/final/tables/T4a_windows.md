# T4a · History length

Validation, seed 650. Both training and prediction use the specified limit. A positive change favors five baskets. The subgroups use available history. Intervals resample customers.

| Model | Group | Baskets | Metric | 5 baskets | 20 baskets | Change | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Basket SASRec | All | 3566 | nDCG@10 | 0.17320 | 0.16281 | +0.01039 | [+0.007030, +0.013934] |
| Basket SASRec | All | 3566 | Recall@20 | 0.16386 | 0.15569 | +0.00816 | [+0.003885, +0.012467] |
| Basket SASRec | >5 prior | 2423 | nDCG@10 | 0.17807 | 0.16633 | +0.01174 | [+0.007392, +0.016359] |
| Basket SASRec | >5 prior | 2423 | Recall@20 | 0.16824 | 0.15860 | +0.00964 | [+0.003962, +0.015901] |
| Basket SASRec | ≤5 prior | 1143 | nDCG@10 | 0.16285 | 0.15532 | +0.00753 | [+0.003381, +0.011777] |
| Basket SASRec | ≤5 prior | 1143 | Recall@20 | 0.15455 | 0.14953 | +0.00502 | [-0.000142, +0.010099] |
| Semantic ID · beam | All | 3566 | nDCG@10 | 0.15907 | 0.16216 | -0.00309 | [-0.006381, +0.000212] |
| Semantic ID · beam | All | 3566 | Recall@20 | 0.15273 | 0.15609 | -0.00336 | [-0.006938, +0.000197] |
| Semantic ID · beam | >5 prior | 2423 | nDCG@10 | 0.16824 | 0.17352 | -0.00528 | [-0.009569, -0.000782] |
| Semantic ID · beam | >5 prior | 2423 | Recall@20 | 0.15981 | 0.16410 | -0.00429 | [-0.009295, +0.000646] |
| Semantic ID · beam | ≤5 prior | 1143 | nDCG@10 | 0.13965 | 0.13808 | +0.00157 | [-0.002499, +0.005501] |
| Semantic ID · beam | ≤5 prior | 1143 | Recall@20 | 0.13771 | 0.13910 | -0.00138 | [-0.005439, +0.002355] |

[Full CSV](T4a_windows.csv) · [Review guide](../README.md)
