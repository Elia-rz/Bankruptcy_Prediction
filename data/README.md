# Data files

| File | Origin | Use |
| --- | --- | --- |
| raw/train.csv | Original train_data.csv, unchanged bytes | 5,807 companies; 95 predictors, Bankrupt?, and Index. |
| raw/test.csv | Original test_data.csv, unchanged bytes | 1,012 companies; same predictors and Index, no labels. |
| reference/original_training_clusters.csv | Original Section1&2(Clusters).csv, unchanged bytes | Historical nine-PC representation and cluster labels. |
| reference/original_test_pca.csv | Original pca.csv, unchanged bytes | Historical test PCs produced by separately fitted preprocessing. |
| reference/original_submission.csv | Original Group3_WS1_Results.csv, unchanged bytes | Historical course submission; unnamed index and predictions. |

The cleaned model workflow reads **only the two raw CSVs**. It never trains or evaluates on the historical derived files. Feature names contain original leading spaces; the loader preserves those names and drops Index and Bankrupt? from model inputs.

New predictions are written to `results/test_predictions.csv` with an explicit Index header and the original course's one-based submission row order. The raw test Index runs from 0 to 1,011; the course submission convention runs from 1 to 1,012. That conversion is intentional and does not reorder observations.

The files were supplied as course materials. Their upstream citation and redistribution terms were not included, and no new dataset license is asserted. Source hashes and renamed destinations are recorded in `reports/source_manifest.json`.
