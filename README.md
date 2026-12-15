# Next-basket recommendation with semantic product IDs

Can similar product codes help predict a shopper’s next order? On Online Retail II, semantic codes improved the standalone generator. Once we added recent purchase counts, most of the gain came from purchase history. The best way to find repeat purchases also missed nearly every first purchase.

**[Run guide](NextBasket/README.md)** · **[Results and figures](NextBasket/reports/final/README.md)** · **[Data sources](NextBasket/data/README.md)** · **[Download ZIP](https://github.com/wszxs/si650-next-basket/archive/refs/heads/main.zip)**

Xiazhe Bai, Yangyang Zhao and Bojun Zhang · SI 650 / EECS 549 · Fall 2026

## Run the interactive demo

Use 64-bit Python 3.10. The repository includes the catalog, processed baskets, saved rankings and model checkpoints. The demo runs on CPU. If you downloaded the ZIP, extract it and open a terminal in the folder containing `demo.py`. Otherwise clone the repository first.

```sh
git clone --depth 1 https://github.com/wszxs/si650-next-basket.git
cd si650-next-basket/NextBasket
```

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py --web
```

**macOS or Linux**

```sh
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py --web
```

Open [127.0.0.1:8650](http://127.0.0.1:8650/) and keep the terminal running. Press Ctrl+C to stop.

1. Choose **Saved rankings** and compare the two visits **A1** and **A2**. A recent purchase helped the hybrid rank the right bag first on one visit. The shopper then switched bags.
2. Switch to **My own baskets** and **Live CPU inference**. Enter `85099C,22386 | 85099C,20725` to try two orders, oldest first. Each vertical bar starts another basket.

The demo offers nine methods. The study evaluates 13 configurations. Use saved rankings for comparisons with the published results because live CPU calculations can change close ranks.

## What we found

We ranked 20 products from a fixed catalog of 4,226 items for each basket. The test averages cover 6,198 baskets with a prior order and at least one in-catalog target. Only training seed 650 reached test.

| Method | nDCG@10 | Recall@20 | Repeat recall@20 | First-purchase recall@20 |
| --- | ---: | ---: | ---: | ---: |
| Full-history repurchase | 0.2490 | 0.2556 | 44.45% | 0.20% |
| Basket SASRec | 0.1358 | 0.1381 | 20.69% | 3.19% |
| Shuffled IDs, beam | 0.0927 | 0.0886 | 12.69% | 2.53% |
| Semantic IDs, beam | 0.1416 | 0.1390 | 19.99% | 3.78% |
| History + shuffled IDs | 0.2831 | 0.2898 | 50.79% | 0.25% |
| History + semantic IDs | 0.2840 | 0.2924 | 50.86% | 0.46% |
| Hybrid + discovery slot | 0.2840 | 0.2862 | 49.62% | 0.75% |

Repeat and first-purchase recall each average over baskets with at least one target of that type. A basket can enter both groups.

With beam search, the semantic generator gained **0.0489 nDCG@10** over its shuffled control (95% paired interval [+0.0441, +0.0539]). In the hybrid the corresponding difference was **+0.0008** [−0.0008, +0.0024]. That interval includes zero. The effect of code assignment inside the hybrid is inconclusive. See the [paired comparisons](NextBasket/reports/final/tables/T3b_contrasts.md) and [limits of the evidence](NextBasket/reports/final/key_findings.md).

![Two paths from basket history and semantic codes to a ranked list](NextBasket/reports/final/figures/F1_method.png)

## Inspect the study

| Question | Files |
| --- | --- |
| How were baskets and codes built? | [Cleaning](NextBasket/scripts/prepare_retail.py) · [Residual k-means](NextBasket/scripts/prepare_stage3_codes.py) · [Code audit](NextBasket/reports/stage3/sid_quality/audit.json) |
| How are products ranked? | [Model](NextBasket/scripts/neural_recommendation.py) · [Scoring](NextBasket/scripts/final_retrieval.py) · [Frozen evaluation protocol](NextBasket/reports/final_evaluation/frozen_protocol.json) |
| How stable are the results? | [Intervals](NextBasket/reports/final/tables/T3a_test.md) · [History length and training seeds on validation](NextBasket/supplement/README.md) |
| What did the models miss? | [Examples](NextBasket/reports/error_analysis/case_rankings.json) · [Repeat and first-purchase results](NextBasket/reports/error_analysis/repeat_discovery.csv) |

From `NextBasket`, run `python scripts/check_key_findings.py` to check the reported numbers against archived summaries. The [full guide](NextBasket/README.md) covers terminal input, tests, data preparation and optional retraining. This release covers the retail recommendation study. The earlier ESCI search pilot is outside its scope.

## Data credit

Daqing Chen (2012), [Online Retail II](https://doi.org/10.24432/C5CG6D), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We include the derived tables and link to the original workbook. We filtered invalid records, merged simultaneous orders, deduplicated products within baskets and split the histories chronologically. [Dataset notes and checksums](NextBasket/data/README.md) document the changes.
