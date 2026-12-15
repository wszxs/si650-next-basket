# T5 · Recorded neural training and prediction times

GPU used for every run — NVIDIA GeForce RTX 3060 Laptop GPU. Prediction is mean elapsed time per full validation pass over 3,636 baskets. Includes batching and ranking. Training excludes validation. Two runs were interrupted and later completed. Their raw times remain in the CSV. No controlled latency benchmark was run.

| Model | History | Seed | Parameters | Best epoch | Training (s) | Prediction (s/pass) | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Permuted ID · beam | 20 | 650 | 692,453 | 5 | 247.1 | 5.56 | 184.2 |
| Basket SASRec | 20 | 650 | 809,088 | 5 | 121.6 | 1.55 | 36.6 |
| Semantic ID · beam | 20 | 650 | 692,453 | 5 | 263.1 | 6.14 | 184.2 |
| Basket SASRec | 5 | 650 | 809,088 | 5 | 133.3 | 1.50 | 36.6 |
| Semantic ID · beam | 5 | 650 | 692,453 | 5 | 285.4 | 6.25 | 185.1 |
| Permuted ID · beam | 20 | 651 | 692,453 | 5 | 269.3 | 6.30 | 184.2 |
| Basket SASRec | 20 | 651 | 809,088 | 5 | 140.8 | 1.51 | 36.6 |
| Semantic ID · beam | 20 | 651 | 692,453 | 4 | Interrupted | 5.71 | 184.2 |
| Permuted ID · beam | 20 | 652 | 692,453 | 5 | Interrupted | 4.98 | 185.4 |
| Basket SASRec | 20 | 652 | 809,088 | 5 | 136.2 | 1.66 | 36.6 |
| Semantic ID · beam | 20 | 652 | 692,453 | 5 | 288.6 | 6.39 | 185.4 |

[Full CSV](T5_cost.csv) · [Review guide](../README.md)
