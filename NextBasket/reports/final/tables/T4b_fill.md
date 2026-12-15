# T4b · Repurchase first and model completion

Validation. Both methods preserve the full repeat ranking. Compare filling open slots with a model versus training popularity. “Open” means fewer than 20 distinct previous catalog products. Explore HR uses only baskets with first purchases.

| Fill method | Group | Baskets | Metric | Model | Popularity | Change | 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SASRec fill | All | 3566 | nDCG@10 | 0.26943 | 0.26950 | -0.00007 | [-0.000255, +0.000107] |
| SASRec fill | All | 3566 | Recall@20 | 0.26841 | 0.26757 | +0.00083 | [+0.000235, +0.001495] |
| SASRec fill | All | 2826 | Explore HR@20 | 0.01592 | 0.01274 | +0.00318 | [-0.000706, +0.007268] |
| SASRec fill | Open | 358 | nDCG@10 | 0.37512 | 0.37583 | -0.00070 | [-0.002579, +0.001049] |
| SASRec fill | Open | 358 | Recall@20 | 0.50995 | 0.50164 | +0.00831 | [+0.002399, +0.014700] |
| SASRec fill | Open | 240 | Explore HR@20 | 0.18750 | 0.15000 | +0.03750 | [-0.008584, +0.085470] |
| Semantic fill · beam 50 | All | 3566 | nDCG@10 | 0.26947 | 0.26950 | -0.00003 | [-0.000129, +0.000053] |
| Semantic fill · beam 50 | All | 3566 | Recall@20 | 0.26805 | 0.26757 | +0.00048 | [-0.000004, +0.000964] |
| Semantic fill · beam 50 | All | 2826 | Explore HR@20 | 0.01557 | 0.01274 | +0.00283 | [-0.000732, +0.006433] |
| Semantic fill · beam 50 | Open | 358 | nDCG@10 | 0.37552 | 0.37583 | -0.00031 | [-0.001280, +0.000501] |
| Semantic fill · beam 50 | Open | 358 | Recall@20 | 0.50637 | 0.50164 | +0.00474 | [+0.000009, +0.009790] |
| Semantic fill · beam 50 | Open | 240 | Explore HR@20 | 0.18333 | 0.15000 | +0.03333 | [-0.008891, +0.078189] |

[Full CSV](T4b_fill.csv) · [Review guide](../README.md)
