# Generative Next-Basket Recommendation with Semantic Product IDs

What will the shopper buy next?

**[Team review and figures](reports/final/README.md)** | [Six-page PDF](reports/final/figures/NextBasket_figures.pdf) | [Test intervals](reports/final/tables/T3a_test.md) | [Paired differences](reports/final/tables/T3b_contrasts.md)

SI 650 / EECS 549 · Xiazhe Bai, Yangyang Zhao and Bojun Zhang

Given a shopper's previous orders, return 20 products from a fixed catalog of 4,226 items. Compare a generative model with semantic IDs, a shuffled-ID control, basket SASRec and simple reorder rules. The hybrid adds recent purchase frequency to the model's score.

## Run the interactive demo

Clone the [`main` branch](https://github.com/wszxs/si650-next-basket/tree/main) or extract the entire archive. Open a terminal in `NextBasket`, the folder containing `demo.py`. The demo runs locally on CPU. It includes all 11 checkpoints, catalog codes and processed baskets. No account, model download, raw workbook or GPU is needed after dependency installation.

Use 64-bit Python 3.10. The following Windows commands use an isolated environment.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py --web
```

On macOS or Linux, create the environment with `python3.10 -m venv .venv`, install `requirements.txt` with `.venv/bin/python -m pip install -r requirements.txt` and run `.venv/bin/python demo.py --web`. Use a compatible PyTorch wheel for your platform. Windows was the tested platform.

Open **[http://127.0.0.1:8650/](http://127.0.0.1:8650/)** after the terminal prints the address. Keep the terminal open. Stop with Ctrl+C. If the port is occupied, pass `--port 8651` and use the printed address. On Windows, `start_demo.cmd` starts the same server using the local .venv, a Miniconda environment named pytorch if present, or Python on PATH.

1. Start with **A1**, Hybrid, and Semantic ID (exact) as the comparison. Select **Saved rankings** and click **Show recommendations**. The shopper bought bag 85099C in the three most recent baskets. It moves from rank 13 to rank 1.
2. Switch to **A2**, the shopper's next order. The red bag 85099B is missing from the hybrid. Rank with **Hybrid + 1 new item**. It now appears at rank 20. A dash in the comparison column means the item fell outside that model's first 20.
3. Select **My own baskets** and **Live CPU inference**. Enter `85099C,22386 | 85099C,20725` and try another model. Use the catalog search to look up more IDs. List each basket oldest to newest, with commas or spaces inside it and a vertical bar between orders. Duplicates within an order count once. Custom histories have no target labels. Use sample IDs only, since the page stores input in the local URL.

**Live** computes predictions from previous baskets with the actual checkpoints. **Saved** reads the original rankings for the five test examples and supported validation methods. Small differences are possible with CPU precision, especially near ties and beam cutoffs. The model receives no future labels. We join the actual next order only after ranking. The history tag uses all prior purchases. A new item can still be in the training catalog. The semantic ID column is a catalog annotation, even for methods that ignore it.

### Terminal alternative

In the rest of this guide, `python` means the interpreter in your chosen environment. Use the full path above if it is not active.

```text
python demo.py
python demo.py --case A2 --model discovery --top 20 --replay
python demo.py --history "85099C,22386 | 85099C,20725" --model semantic --top 5
```

The first command opens a prompt. Try `case A2`, `model discovery`, `top 20`, `replay`, `live`, `find mirror`, `basket 20866 | 20867,22386`, `help` and `quit`. Use `python demo.py --help` for method names. The default method is `history_semantic`.

## Explore the validation baskets

Try **V01** with **Semantic ID (beam)** versus **Repurchase** and **Saved rankings**. V01 to V04 show first purchases, V05 to V07 show missed repeats, and V08 to V10 show failures by both methods. **Random validation basket** samples one of 3,566 eligible rows. Its R number can be reused in the terminal. Switch to live mode for hybrid validation examples. Saved validation replay supports semantic and permuted beam search, SASRec, popularity and repurchase. The five test examples support every saved method.

The page shows nDCG@10 and Recall@20 for the displayed list and the comparison list. Expand recent purchases for descriptions from up to three prior orders. Custom input has no true next basket and receives no score.

```text
python demo.py --case V01 --model semantic --replay
python demo.py --random-validation --model sasrec
```

See [supplementary methods and commands](supplement/README.md), [all ranking diagnostics](reports/final/analysis/methods.csv), [ten validation cases](reports/final/analysis/cases.csv) and [training seeds](supplement/tables/a4_seeds.csv). New training uses validation only. The test results below retain the original seed and selection rules.

## Check the reported results on CPU

Run these in a freshly extracted copy. Preserve original line endings when copying source files because the frozen protocol checks byte-level SHA-256 hashes. Do not run Python with optimization enabled.

```text
python -m unittest discover -s tests -v
python scripts/verify_final_test.py
python scripts/verify_error_analysis.py
```

The tests exercise ranking, losses, time windows, tie breaking, the discovery rule, all nine demo methods and HTTP requests. The first verifier checks inputs, code, checkpoint and prediction hashes. It recalculates metrics from 82,836 saved lists across 13 configurations and regenerates paired intervals from 5,000 customer bootstrap samples. The second checks 13 methods, subgroup totals, five cases and score traces. These commands refresh derived CSV and JSON files. They do not train models or rescore the held-out data. For a fresh audit of the two residual K-means levels, install scikit-learn 1.7.2, SciPy 1.15.3 and threadpoolctl 3.6.0 and run `python scripts/audit_sid_quality.py` with the supplied embeddings. Different numerical libraries can affect the exact refit.

| Key file | What to check |
| --- | --- |
| `reports/retail_summary.json` | Counts, exclusions and chronological split |
| `reports/stage3/sid_quality/audit.json` | Description dates, collisions and permutation |
| `reports/stage3/validation_training/validation_metrics.csv` | Six validation methods and selected epochs |
| `reports/final_evaluation/frozen_protocol.json` | Locked models, parameters and comparisons |
| `reports/final_evaluation/test_metrics.csv` | All 13 test rows, including subgroup recall |
| `reports/final_evaluation/paired_differences.csv` | Paired changes and percentile intervals |
| `reports/error_analysis/` | Case rankings, misses, subgroup counts and exploratory validation probes |
| `outputs/final_evaluation/` | Original lists, one JSONL per configuration |
| `scripts/neural_recommendation.py`, `scripts/final_retrieval.py` | Encoders, losses, constrained decoding and exact scores |

Test has 6,372 baskets with history. Of these, 6,198 have a catalog target. The hybrid's nDCG@10 is 0.2840 and Recall@20 is 0.2924. The two groups for repeat and first-time recall overlap. New-to-shopper recall is only 0.46% for the hybrid. For the report's numeric evidence, use the archived files.

## Optional research reproduction

The following steps are separate from the interactive demo. The original experiment used Python 3.10.18 on Windows, PyTorch 2.7.1+cu126, mixed precision and an RTX 3060 Laptop GPU. Use a separate environment. Run this from the extracted package. The helper refuses to overwrite an existing run.

```text
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-research.txt
python scripts/new_run.py
cd ../NextBasket-run
python scripts/audit_sid_quality.py
python tests/test_stage3.py
python scripts/train_stage3_recommendation.py --model all
python scripts/verify_validation_training.py
python scripts/select_retrieval.py
python scripts/discovery_slots.py
python scripts/run_final_test.py freeze
python scripts/run_final_test.py test
python scripts/verify_final_test.py
python scripts/analyze_final_errors.py
python scripts/check_adaptive_slot.py
python scripts/check_older_history.py
python scripts/verify_error_analysis.py
```

The new folder starts with frozen data, codes, baseline predictions and weights. Skip the training command to reuse those weights. The validation verifier writes a new checkpoint manifest. The two history probes after error analysis use validation only. Keep the original archive intact. Retraining and GPU libraries can change the numbers. To draw additional plots use `scripts/plot_validation_training.py`, `scripts/plot_final_test.py` and `scripts/plot_final_errors.py` with Python.

To re-encode descriptions instead of using the supplied vectors, run the next two commands **inside the fresh run before the SID audit** with network access for the first command. Retrain all three models if the code assignment changes.

```text
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', local_dir='models/sentence_encoder', allow_patterns=['*.json','vocab.txt','model.safetensors'])"
python scripts/prepare_stage3_codes.py
```

For an independent raw-data rebuild, download the [UCI archive](https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip). Create the folder 'data/raw' and extract the workbook there as 'data/raw/online_retail_II.xlsx'. Its SHA-256 is `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`. In a separate Python 3.12 environment, install `requirements-retail.txt` and run `python scripts/prepare_retail.py`. Compare `rebuild/reports/retail_summary.json` to the archived counts. This separate output path protects the frozen Parquet inputs. The original data was processed with Python 3.12.14.

## Sources and scope

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), Daqing Chen (2012), UCI Machine Learning Repository, DOI 10.24432/C5CG6D, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We cleaned the transactions, grouped them by customer and time, and derived a catalog, purchase histories and target sets. The package contains these derived tables. Text features come from [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). MiniLM weights are excluded. See the [dataset notes](data/README.md) for the original workbook and the preprocessing steps.

This release focuses on next-basket recommendation. It omits the ESCI data, reranker and search pipeline. Older configuration fields, shared helper functions and manifest entries remain byte-identical where needed to verify the recorded experiment. The stage numbers in those files refer to the original data, baseline and training pipeline. The final selection and test protocol is in `reports/final_evaluation`.
