# T3b · Prespecified paired test differences

6,198 eligible test baskets from 2,576 customers. 5,000 paired customer resamples, seed 650, basket-weighted means and unadjusted 95% percentile intervals. Differences are left minus right. ↑ and ↓ indicate an interval strictly above or below zero. An interval containing zero is inconclusive. “All tied” means every observed basket had the same metric. No multiplicity correction.

| Left | Right | Metric | Difference | 95% CI | Evidence |
| --- | --- | --- | --- | --- | --- |
| Semantic ID · beam | Permuted ID · beam | nDCG@10 | +0.048876 | [+0.044052, +0.053892] | ↑ Higher |
| Semantic ID · beam | Permuted ID · beam | Recall@20 | +0.050379 | [+0.044407, +0.056658] | ↑ Higher |
| Semantic ID · beam | Basket SASRec | nDCG@10 | +0.005799 | [+0.001665, +0.009937] | ↑ Higher |
| Semantic ID · beam | Basket SASRec | Recall@20 | +0.000879 | [-0.003372, +0.005111] | Inconclusive |
| Semantic ID · beam | Repurchase | nDCG@10 | -0.107429 | [-0.115326, -0.099837] | ↓ Lower |
| Semantic ID · beam | Repurchase | Recall@20 | -0.116682 | [-0.125376, -0.108392] | ↓ Lower |
| Semantic ID · exact | Semantic ID · beam | nDCG@10 | +0.000239 | [-0.000641, +0.001128] | Inconclusive |
| Semantic ID · exact | Semantic ID · beam | Recall@20 | +0.003719 | [+0.001687, +0.005744] | ↑ Higher |
| Semantic ID · exact | Permuted ID · exact | nDCG@10 | +0.048546 | [+0.043709, +0.053480] | ↑ Higher |
| Semantic ID · exact | Permuted ID · exact | Recall@20 | +0.045516 | [+0.039844, +0.051204] | ↑ Higher |
| History + semantic ID | Semantic ID · exact | nDCG@10 | +0.142164 | [+0.133274, +0.151173] | ↑ Higher |
| History + semantic ID | Semantic ID · exact | Recall@20 | +0.149743 | [+0.139667, +0.160055] | ↑ Higher |
| History + semantic ID | Repurchase | nDCG@10 | +0.034974 | [+0.030254, +0.040082] | ↑ Higher |
| History + semantic ID | Repurchase | Recall@20 | +0.036779 | [+0.031900, +0.042118] | ↑ Higher |
| History + semantic ID | Repurchase · last 20 | nDCG@10 | +0.029562 | [+0.026471, +0.032843] | ↑ Higher |
| History + semantic ID | Repurchase · last 20 | Recall@20 | +0.028751 | [+0.024921, +0.032742] | ↑ Higher |
| History + semantic ID | History + popularity | nDCG@10 | +0.002752 | [+0.001025, +0.004453] | ↑ Higher |
| History + semantic ID | History + popularity | Recall@20 | +0.005285 | [+0.003158, +0.007528] | ↑ Higher |
| History + semantic ID | History + permuted ID | nDCG@10 | +0.000823 | [-0.000827, +0.002439] | Inconclusive |
| History + semantic ID | History + permuted ID | Recall@20 | +0.002579 | [+0.000657, +0.004531] | ↑ Higher |
| Hybrid + discovery slot | History + semantic ID | nDCG@10 | +0.000000 | [+0.000000, +0.000000] | All tied |
| Hybrid + discovery slot | History + semantic ID | Recall@20 | -0.006184 | [-0.007278, -0.005146] | ↓ Lower |

[Full CSV](T3b_contrasts.csv) · [Review guide](../README.md)
