# Key findings for the report

**Generative Next-Basket Recommendation with Semantic Product IDs**

This sheet sets what the report may claim. Every number comes from a file in the Sources table, and `scripts/check_key_findings.py` checks each one. Test results are for seed 650 on 6,198 eligible test baskets. Seed comparisons use validation only.

## RQ1 · Do semantic product IDs improve generative recommendation?

**Claim 1. Semantic IDs clearly help the generator on its own.** With beam search, the semantic-ID generator reached nDCG@10 0.1416 on test, against 0.0927 for the same model with permuted IDs: +0.0489, 95% CI [+0.0441, +0.0539]. Recall@20 rose by +0.0504 [+0.0444, +0.0567]. On validation the gain held at all three training seeds (+0.0579, +0.0460, +0.0349; mean +0.0463, SD 0.0115).

**Claim 2. In the hybrid, the gain comes from purchase history, not from the codes.** Adding the decayed purchase-history score raised the semantic model from 0.1418 (exact scoring) to 0.2840 nDCG@10. The same hybrid with permuted IDs reached 0.2831. The difference, +0.0008 [-0.0008, +0.0024], includes zero. With training popularity in place of the model, the hybrid already reached 0.2812. On Recall@20 the semantic hybrid is slightly ahead of the permuted one, +0.0026 [+0.0007, +0.0045].

- Write: the hybrid's gain over repurchase (+0.0350 nDCG@10, [+0.0303, +0.0401]) comes mainly from the recency-weighted history term.
- Do not write that semantic IDs make the hybrid better, or call the semantic hybrid the best model without its interval.

**Claim 3. The semantic generator and SASRec are comparable.** On test at seed 650, the semantic generator was slightly ahead on nDCG@10 (+0.0058 [+0.0017, +0.0099]) and level on Recall@20 (+0.0009 [-0.0034, +0.0051]). On validation it was behind SASRec at all three seeds (-0.0006, -0.0152, -0.0113; mean -0.0090).

- Write "comparable to SASRec". Do not write "better than SASRec".

## RQ2 · Repurchase versus discovery

Of the 6,198 eligible test baskets, 5,661 contain a repeat target and 4,849 contain a first purchase. A basket can be in both groups.

| Method | Repeat Recall@20 | First-purchase Recall@20 |
| --- | ---: | ---: |
| Repurchase | 44.45% | 0.20% |
| Basket SASRec | 20.69% | 3.19% |
| Semantic ID generator (beam) | 19.99% | 3.78% |
| Permuted ID generator (beam) | 12.69% | 2.53% |
| History + semantic IDs (hybrid) | 50.86% | 0.46% |
| Hybrid + discovery slot | 49.62% | 0.75% |

**Claim 4. No method does both.** History-based rankings recover about half of the repeat items but almost no first purchases. The neural generators find the most first purchases but recover less than half as many repeats as repurchase.

**Claim 5. Semantic IDs help discovery more than SASRec does.** The semantic generator had the highest first-purchase recall of all 13 test configurations (3.78%, against 3.19% for SASRec). On validation it was ahead of SASRec on first-purchase recall at all three seeds (mean +0.0081).

**Claim 6. Reserving one slot for a new item is a weak fix.** It raised first-purchase recall from 0.46% to 0.75%, left nDCG@10 unchanged in all 6,198 baskets and cost 0.0062 Recall@20 ([-0.0073, -0.0051]).

**Claim 7. The neural lists lean toward popular products.** On test, the mean training-popularity percentile of recommended products was 97.4 for the semantic generator, 98.6 for SASRec and 98.2 for permuted IDs, against 89.3 for repurchase.

## Limitations to state

- **Possibly undertrained.** 10 of the 11 training runs had their best validation nDCG@10 at the final (fifth) epoch, including all three checkpoints used on test. More epochs might change the comparison.
- **One seed on test.** Only seed 650 was evaluated on test. The seed checks used validation, fixed codes and one fixed permutation, so they do not measure variation from re-clustering or a new permutation.
- **Multiple comparisons.** The 22 paired intervals are not adjusted for multiple comparisons.
- **Catalog limit.** 21.4% of test target items were outside the training catalog, so no method could recommend them.
- **Freeze evidence.** The freeze and the test run were committed together. Their order is shown by the protocol timestamps (frozen 2026-12-12 21:54:51 UTC, test finished 21:57:06 UTC) and by the hash chain from selection to test outputs, which `scripts/verify_final_test.py` checks.

## Sources

| Numbers | File | Fields |
| --- | --- | --- |
| Test metrics and repeat / first-purchase recall | `reports/final_evaluation/test_metrics.csv` | `ndcg_at_10`, `recall_at_20`, `repeat_recall_at_20`, `new_to_user_recall_at_20` by `method` |
| Paired differences and intervals | `reports/final_evaluation/paired_differences.csv` | `delta`, `ci_lower`, `ci_upper`, `ties` by `method`, `reference`, `metric` |
| Basket counts and outside-catalog share | `reports/final_evaluation/verification.json` | `eligible_baskets`, `repeat.baskets`, `new_to_user.baskets`, `population.outside_catalog_target_fraction` |
| Seed results | `supplement/tables/a4_seeds.csv` | rows `semantic_minus_permuted` and `semantic_minus_sasrec` |
| Best epochs | `supplement/tables/learning_curves.csv`, `reports/final_evaluation/frozen_protocol.json` | epoch of the highest `ndcg_at_10` per run; `checkpoints.*.epoch` |
| Popularity percentiles | `reports/final/analysis/methods.csv` | `mean_popularity_percentile` where `split` is `test` |
| Freeze timestamps | `reports/final_evaluation/frozen_protocol.json`, `reports/final_evaluation/test_run.json` | `frozen_utc`, `finished_utc` |
