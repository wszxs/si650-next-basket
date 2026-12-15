# T3a · Test estimates and intervals

6,198 eligible test baskets from 2,576 customers. 5,000 paired customer resamples, seed 650, basket-weighted means and unadjusted 95% percentile intervals. These intervals describe individual scores. See [T3b](T3b_contrasts.md) for paired comparisons.

| Method | nDCG@10 [95% CI] | Recall@20 [95% CI] | HR@20 | Coverage@20 |
| --- | --- | --- | --- | --- |
| Uniform random | 0.00493 [0.00421, 0.00578] | 0.00532 [0.00454, 0.00622] | 0.08470 | 100.00% |
| Popularity | 0.06894 [0.06435, 0.07384] | 0.06150 [0.05803, 0.06542] | 0.50452 | 0.47% |
| Repurchase | 0.24900 [0.23848, 0.26002] | 0.25564 [0.24221, 0.26922] | 0.78767 | 68.39% |
| Basket SASRec | 0.13577 [0.12866, 0.14340] | 0.13808 [0.12977, 0.14652] | 0.66473 | 13.96% |
| Permuted ID · beam | 0.09269 [0.08701, 0.09858] | 0.08858 [0.08218, 0.09544] | 0.54953 | 8.99% |
| Semantic ID · beam | 0.14157 [0.13455, 0.14932] | 0.13896 [0.13018, 0.14812] | 0.65747 | 15.43% |
| Repurchase · last 20 | 0.25441 [0.24299, 0.26624] | 0.26367 [0.24952, 0.27794] | 0.79155 | 68.29% |
| Permuted ID · exact | 0.09326 [0.08759, 0.09925] | 0.09716 [0.09053, 0.10412] | 0.57841 | 8.28% |
| Semantic ID · exact | 0.14181 [0.13475, 0.14952] | 0.14268 [0.13375, 0.15185] | 0.66763 | 14.62% |
| History + popularity | 0.28122 [0.26923, 0.29334] | 0.28713 [0.27238, 0.30202] | 0.81300 | 57.50% |
| History + permuted ID | 0.28315 [0.27127, 0.29511] | 0.28984 [0.27473, 0.30497] | 0.81817 | 57.64% |
| History + semantic ID | 0.28397 [0.27214, 0.29598] | 0.29242 [0.27735, 0.30755] | 0.81720 | 57.97% |
| Hybrid + discovery slot | 0.28397 [0.27214, 0.29598] | 0.28624 [0.27152, 0.30115] | 0.81446 | 57.15% |

[Full CSV](T3a_test.csv) · [Review guide](../README.md)
