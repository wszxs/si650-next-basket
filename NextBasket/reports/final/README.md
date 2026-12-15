# Next basket recommendation team review

Start with **F2** for the test results and **F4** for the trade-off between repeats and discovery. [Download all six figures as one PDF](figures/NextBasket_figures.pdf).

## Questions for reviewers

Use [key findings](key_findings.md) for the claims the report may make.

**RQ1 · Does the code assignment help?** On test, semantic minus permuted nDCG@10 was **+0.04888 [+0.04405, +0.05389]** with beam search. With the same history formula it was **+0.00082 [-0.00083, +0.00244]**. The latter interval includes zero. Check the paired intervals in [T3b](tables/T3b_contrasts.md) before attributing the hybrid score to semantic coding.

**RQ2 · Which purchases are recovered?** The hybrid retrieved 50.86% of repeat targets and 0.46% of new targets on average per eligible basket of each type. The semantic beam model retrieved 19.99% and 3.78%. Check the two axis scales in F4 and the different denominators in [the diagnostics](analysis/methods.csv).

**Validation checks.** Across training seeds, the mean nDCG@10 gain of semantic over permuted IDs was +0.04628 (sample SD 0.01152). The codes and permutation were fixed. At seed 650, shortening the input from 20 to five baskets changed SASRec by +0.01039 and the semantic generator by -0.00309. The latter interval spans zero. See [T4a](tables/T4a_windows.md) and [T4c](tables/T4c_seeds.md).

### Review checklist

- [ ] Match F1 to the code map below. Check the distinction between beam search, exact scores and history weighting.
- [ ] Check [validation examples](analysis/cases.csv) V01, V05 and V08 using saved rankings in the [demo](../../README.md). Reviewed comments for each case are in [case_comments.csv](analysis/case_comments.csv).
- [ ] Check the uncertainty labels in T3 and the history subgroups in T4. Only the original seed was tested on the held-out split.
- [ ] Check F4 at presentation size. The panels use different scales. F6 measures prefix overlap among common misses. Only exact matches count toward recall.

## Figures

### F2 · Test scores with 95% confidence intervals

[PDF](figures/F2_test.pdf) · [300 dpi PNG](figures/F2_test.png) · [T3a](tables/T3a_test.md) and [T3b](tables/T3b_contrasts.md)

![Test scores with 95% confidence intervals](figures/F2_test.png)

### F4 · Repeat purchases and first purchases

[PDF](figures/F4_repeat_discovery.pdf) · [300 dpi PNG](figures/F4_repeat_discovery.png) · [Method diagnostics](analysis/methods.csv)

![Repeat purchases and first purchases](figures/F4_repeat_discovery.png)

### F1 · From purchase records to a ranked basket

[PDF](figures/F1_method.pdf) · [300 dpi PNG](figures/F1_method.png) · [Code map](#method-code-map) and [T1](tables/T1a_splits.md)

![From purchase records to a ranked basket](figures/F1_method.png)

### F3 · Learning curves for three training seeds

[PDF](figures/F3_learning.pdf) · [300 dpi PNG](figures/F3_learning.png) · [Epoch records](../../supplement/tables/learning_curves.csv)

![Learning curves for three training seeds](figures/F3_learning.png)

### F5 · Five prior baskets versus twenty

[PDF](figures/F5_history.pdf) · [300 dpi PNG](figures/F5_history.png) · [T4a](tables/T4a_windows.md)

![Five prior baskets versus twenty](figures/F5_history.png)

### F6 · Semantic overlap on missed products

[PDF](figures/F6_prefixes.pdf) · [300 dpi PNG](figures/F6_prefixes.png) · [Common misses](analysis/common_misses.csv)

![Semantic overlap on missed products](figures/F6_prefixes.png)

## Tables

| Table | Rows | Download |
| --- | --- | --- |
| [T1a · Chronological split](tables/T1a_splits.md) | 3 | [CSV](tables/T1a_splits.csv) |
| [T1b · Transaction cleaning](tables/T1b_cleaning.md) | 8 | [CSV](tables/T1b_cleaning.csv) |
| [T2 · Validation results](tables/T2_validation.md) | 17 | [CSV](tables/T2_validation.csv) |
| [T3a · Test estimates and intervals](tables/T3a_test.md) | 13 | [CSV](tables/T3a_test.csv) |
| [T3b · Prespecified paired test differences](tables/T3b_contrasts.md) | 22 | [CSV](tables/T3b_contrasts.csv) |
| [T4a · History length](tables/T4a_windows.md) | 12 | [CSV](tables/T4a_windows.csv) |
| [T4b · Repurchase first and model completion](tables/T4b_fill.md) | 12 | [CSV](tables/T4b_fill.csv) |
| [T4c · Training stability](tables/T4c_seeds.md) | 10 | [CSV](tables/T4c_seeds.csv) |
| [T5 · Recorded neural training and prediction times](tables/T5_cost.md) | 11 | [CSV](tables/T5_cost.csv) |

## Method code map

| Step | Implementation |
| --- | --- |
| 01 · Source and cleaning | [prepare_retail.py](../../scripts/prepare_retail.py) |
| 02 · Baskets, time split and fixed catalog | [prepare_retail.py](../../scripts/prepare_retail.py) |
| 03 · MiniLM, residual K-means, collision suffix and permutation | [prepare_stage3_codes.py](../../scripts/prepare_stage3_codes.py) |
| 04 · Shared model architecture and training | [neural_recommendation.py](../../scripts/neural_recommendation.py) · [train_stage3_recommendation.py](../../scripts/train_stage3_recommendation.py) |
| 05 · Trie-constrained beam search | [neural_recommendation.py](../../scripts/neural_recommendation.py) · [train_stage3_recommendation.py](../../scripts/train_stage3_recommendation.py) |
| 06 · Full joint scores and the recency term | [final_retrieval.py](../../scripts/final_retrieval.py) · [select_retrieval.py](../../scripts/select_retrieval.py) |
| 07 · SASRec and count-based controls | [neural_recommendation.py](../../scripts/neural_recommendation.py) · [baseline_models.py](../../scripts/baseline_models.py) · [final_retrieval.py](../../scripts/final_retrieval.py) |
| 08 · Top lists, discovery slot and evaluation | [discovery_slots.py](../../scripts/discovery_slots.py) · [run_final_test.py](../../scripts/run_final_test.py) · [evaluation.py](../../scripts/evaluation.py) · [verify_final_test.py](../../scripts/verify_final_test.py) |

The beam generator prunes invalid prefixes. The exact path evaluates all valid tuples. The history score uses the log of one plus decayed basket frequency and a weighted model log score. The popularity control replaces that log score with log training counts. The discovery variant protects the first ten positions.

## Reproduction

From NextBasket, use the demo environment with Matplotlib installed. The build only reads saved results and customer IDs for paired resampling. No neural inference or training is required.

```text
python -m pip install matplotlib==3.10.8
python -B scripts/make_figures.py
python -B -m unittest discover -s tests -p test_review.py
```

The build verifies the frozen protocol, the individual test files, every archived paired interval and the supplementary table digests. [Audit manifest](review_manifest.json) · [Validation experiments](../../supplement/README.md) · [Original test metrics](../final_evaluation/test_metrics.csv).
