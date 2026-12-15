# Validation experiments and archived ranking diagnostics

The main experiment and its frozen test scores use seed 650. All new training and model comparisons use validation only. The diagnostic script reads existing rankings and never calls a model. The [validation notes](results.md) include figures and a Chinese summary. All commands below start in NextBasket.

## Saved rankings

Use the CPU demo environment to run the following commands.

```text
python -B scripts/analysis_rankings.py
python -B -m unittest discover -s tests
python -B supplement/test_controls.py
```

[Analysis tables](../reports/final/analysis) cover six validation methods and 13 test methods. Inputs, script digests, candidate pool sizes and output hashes appear in audit.json. Original test predictions and selection files are never overwritten.

- [Methods](../reports/final/analysis/methods.csv) reports per-basket means. Similarity averages all 190 distinct pairs of normalized MiniLM vectors per top 20. Diversity equals one minus similarity. Training popularity counts distinct training baskets per product. Percentiles use ascending average ranks for ties divided by 4,226 and scaled to 100. Coverage measures distinct recommended products across eligible baskets.
- [Split counts](../reports/final/analysis/split_counts.csv) uses in-catalog target occurrences. Repeat recall and first-purchase recall use baskets with at least one corresponding target. Explore HR is the fraction with a correct new item among baskets with a new target. Repeat slot ratio uses all eligible lists. Repeat status uses the full observed past.
- [History groups](../reports/final/analysis/history_bins.csv) count prior baskets at prediction time. [Repeat groups](../reports/final/analysis/repeat_bins.csv) use the actual target composition after ranking. The four bins are 0%, (0%, 50%], (50%, 100%) and 100%. Undefined metrics are blank. Neither breakdown changes the model.
- [Common misses](../reports/final/analysis/common_misses.csv) uses target occurrences missed by both beam models. Both lists are mapped back to the original semantic codes. A shared prefix indicates cluster overlap, not a purchase hit.
- [Validation examples](../reports/final/analysis/cases.csv) use NumPy seed 650, sorted sample IDs and a shuffle per stratum. Select four first-purchase hits unique to the semantic model versus repurchase, then three repeat hits unique to repurchase, then three baskets where both lists miss every target. Each shopper is used once. The row number indexes the archived validation parquet starting at zero. These cases illustrate mechanisms and are not prevalence estimates. Review comments manually before use.

## Validation-only experiments

The original GPU setup used Python 3.10, torch 2.7.1+cu126 and requirements-research.txt. To reproduce the CPU fill-in baseline use the demo environment (torch 2.12 CPU). For the remaining training or exact scoring commands use the research environment with CUDA. Run in a disposable copy if regenerating derived files.

```text
python -B supplement/stage1.py
python -B supplement/audit_stage1.py
python -B supplement/fusion.py
python -B supplement/run_grid.py
python -B supplement/verify_grid.py
python -B supplement/compare.py
python -B supplement/figures.py
python -B supplement/summary.py
```

The saved grid is complete. The runner validates and skips completed models. For a fresh run use a separate checkout with an empty supplement/runs folder. Optionally select one group using --only-seed 651. Keep the original stage3 checkpoints. GPU rounding can vary. [Verification](tables/verified_grid.json) records the base revision, commands, input hashes, fixed code assignments, checkpoint reloads and initial weights. The original SASRec initialization hash was reconstructed from seed 650. In the other ten runs it was also recorded at training time.

- A2 uses the last five or twenty baskets during both training and prediction at seed 650. Positional capacity remains twenty. Compare [window effects](tables/a2_5_minus_20.csv) as five minus twenty. The gt5 and le5 subsets use observed history. Both models are trained separately, so predictions can also differ on short histories.
- A3 uses all observed purchases first, then fills missing slots with the popularity list, SASRec or semantic beam search of width 50. The [simple controls](stage1/summary.csv) include recency decay of 0.9 and two tie rules. The [fusion comparison](stage1/fusion/summary.csv) reuses decay 0.9 and source weight 0.1 with full-catalog scores.
- [A4](tables/a4_seeds.csv) compares three 20-basket training seeds using the same semantic codes and fixed permutation. Differences are paired within seed. SD uses a denominator of two. It does not measure fresh codebooks or fresh permutations. Paired intervals resample customers 5,000 times at seed 650 and use unadjusted percentile endpoints.
- [Learning curves](tables/learning_curves.csv) preserve all 55 epochs. Timing outliers over 600 seconds include an interruption. Do not compare their raw elapsed times. Files under reference hold earlier aggregate checks. The initial release was 5cfb2f9. The tests and frozen protocol were already present together there.

