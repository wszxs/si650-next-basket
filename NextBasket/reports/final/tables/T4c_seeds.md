# T4c · Training stability

Validation, 20 baskets. Codes and permutation remain fixed. Differences are paired by seed. SD is the sample standard deviation across runs.

| Model or difference | Metric | 650 | 651 | 652 | Mean | SD |
| --- | --- | --- | --- | --- | --- | --- |
| Basket SASRec | nDCG@10 | 0.16281 | 0.17052 | 0.16828 | 0.16720 | 0.00397 |
| Basket SASRec | Recall@20 | 0.15569 | 0.15883 | 0.15186 | 0.15546 | 0.00349 |
| Semantic ID · beam | nDCG@10 | 0.16216 | 0.15536 | 0.15699 | 0.15817 | 0.00355 |
| Semantic ID · beam | Recall@20 | 0.15609 | 0.15235 | 0.15323 | 0.15389 | 0.00195 |
| Permuted ID · beam | nDCG@10 | 0.10422 | 0.10936 | 0.12209 | 0.11189 | 0.00920 |
| Permuted ID · beam | Recall@20 | 0.09721 | 0.09608 | 0.11318 | 0.10216 | 0.00956 |
| Semantic − permuted | nDCG@10 | 0.05794 | 0.04600 | 0.03490 | 0.04628 | 0.01152 |
| Semantic − permuted | Recall@20 | 0.05888 | 0.05627 | 0.04005 | 0.05173 | 0.01020 |
| Semantic − SASRec | nDCG@10 | -0.00065 | -0.01516 | -0.01129 | -0.00903 | 0.00752 |
| Semantic − SASRec | Recall@20 | 0.00039 | -0.00648 | 0.00137 | -0.00157 | 0.00428 |

[Full CSV](T4c_seeds.csv) · [Review guide](../README.md)
