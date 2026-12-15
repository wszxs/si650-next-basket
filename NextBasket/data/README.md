# Online Retail II

Daqing Chen (2012). [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii). UCI Machine Learning Repository. [DOI 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D). The original workbook and derived data are shared under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Please retain this credit and identify any further changes.

## Original data

The demo uses the included processed files. For a fresh rebuild, extract the workbook to 'NextBasket/data/raw/online_retail_II.xlsx' from the [UCI source archive](https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip)

The two worksheets contain 1,067,371 rows. The workbook SHA-256 is `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`. The source contains numeric customer IDs. Treat them as study identifiers.

## Changes and files

We excluded missing required fields, cancellations, nonpositive quantities or prices, nonmerchandise codes and exact duplicates. We assigned the last line time to each invoice, merged same-time invoices per customer and counted a product only once per basket. This left 776,596 rows and 36,415 baskets. The recommendation task uses strictly earlier orders to predict the next order.

| Table | Contents |
| --- | --- |
| [catalog](processed/retail/catalog.parquet) | 4,226 products with descriptions selected from training data |
| [baskets](processed/retail/baskets.parquet) | Orders grouped by customer and timestamp. Index zero marks products outside the training catalog. |
| [train](processed/retail/train_samples.parquet) | 20,555 examples through May 31, 2011 |
| [validation](processed/retail/validation_samples.parquet) | 3,636 examples from June through August 2011, of which 3,566 have catalog targets |
| [test](processed/retail/test_samples.parquet) | 6,372 examples from September 1 through December 9, 2011, of which 6,198 have catalog targets |

The original [frozen manifest](frozen_manifest.json) records the derived file hashes. The final evaluation checks only its retail inputs. The earlier manifest also lists intermediate tables and ESCI files that are outside this release. See [preprocessing](../scripts/prepare_retail.py), [split statistics](../reports/retail_summary.json) and [rebuild instructions](../README.md).
