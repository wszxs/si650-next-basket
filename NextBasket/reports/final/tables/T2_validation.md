# T2 · Validation results

All methods use the same 3,566 eligible baskets. Neural runs use seed 650. The last-20 frequency control is the truncated repurchase baseline. A3 popularity fill duplicates full-history repurchase. Other training seeds and windows are in T4.

| Group | Method | nDCG@10 | Recall@20 | HR@20 | Coverage@20 |
| --- | --- | --- | --- | --- | --- |
| Original | Uniform random | 0.00422 | 0.00432 | 0.08020 | 1.00000 |
| Original | Popularity | 0.08509 | 0.07712 | 0.56730 | 0.00473 |
| Original | Repurchase | 0.26950 | 0.26757 | 0.79921 | 0.62399 |
| Original | Basket SASRec | 0.16281 | 0.15569 | 0.69125 | 0.13322 |
| Original | Permuted ID · beam | 0.10422 | 0.09721 | 0.59282 | 0.09323 |
| Original | Semantic ID · beam | 0.16216 | 0.15609 | 0.68592 | 0.15050 |
| Additional | Repurchase · last 20 | 0.27450 | 0.27448 | 0.79950 | 0.62825 |
| Additional | Permuted ID · exact | 0.11035 | 0.11003 | 0.61946 | 0.08448 |
| Additional | Semantic ID · exact | 0.16605 | 0.16367 | 0.70836 | 0.14080 |
| Additional | History + popularity | 0.30427 | 0.30091 | 0.82894 | 0.50592 |
| Additional | History + permuted ID | 0.30575 | 0.30516 | 0.83623 | 0.50734 |
| Additional | History + semantic ID | 0.30639 | 0.30561 | 0.83174 | 0.51254 |
| Additional | Hybrid + discovery slot | 0.30639 | 0.30057 | 0.82978 | 0.50260 |
| Supplement | SASRec fill | 0.26943 | 0.26841 | 0.80034 | 0.62518 |
| Supplement | Semantic fill · beam 50 | 0.26947 | 0.26805 | 0.80034 | 0.62754 |
| Supplement | Decay · ID tie | 0.29064 | 0.29493 | 0.81239 | 0.66115 |
| Supplement | Decay · popularity tie | 0.30079 | 0.29932 | 0.82053 | 0.61690 |

[Full CSV](T2_validation.csv) · [Review guide](../README.md)
