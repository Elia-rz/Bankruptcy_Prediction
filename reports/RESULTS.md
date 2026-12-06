# Verified results of the integrated workflow

## Run configuration

The six-candidate default command was executed on the complete supplied raw data. Seed: 42. Development: 4,645 companies, including 158 positive labels. Holdout: 1,162 companies with 40 positive labels. Development CV: three stratified folds. No parameter search was enabled in this recorded run. The default run took 139.27 seconds with single-thread numerical libraries in the execution environment.

All preprocessing and supervised selection were fitted within the relevant evaluation training folds. Stacking base pipelines also relearn preprocessing inside their inner folds. The clustered candidate's router is fitted on the current outer training data. Selection uses development CV recall, with F1 and average precision as tie breakers.

## Development selection scores

| Candidate | Mean recall | Mean precision | Mean F1 |
| --- | ---: | ---: | ---: |
| stacking_elia | 88.0% | 15.2% | 0.259 |
| logistic | 85.5% | 15.8% | 0.267 |
| svm | 79.8% | 17.3% | 0.284 |
| clustered_stacking | 63.2% | 16.5% | 0.262 |
| random_forest | 17.1% | 50.5% | 0.255 |
| dummy | 0.0% | 0.0% | 0.000 |

These values are used for selection. They are not claimed as unbiased performance estimates after model selection. Optional tuning was checked on synthetic data separately; its results were not used in this run.

## Selected model and reserved holdout

Selected: **stacking_elia**.

Confusion matrix, rows = actual [0, 1], columns = predicted [0, 1]:

| Actual / predicted | Not bankrupt | Bankrupt |
| --- | ---: | ---: |
| Not bankrupt | 975 | 147 |
| Bankrupt | 4 | 36 |

Bankruptcy recall: **90.0%**. Precision: **19.7%**. F1: **0.323**. Overall accuracy: **87.0%**. Average precision: **0.575**. ROC AUC: **0.950**.

The model detects 36 of 40 bankrupt companies but labels 147 non-bankrupt companies positive. This follows the recall-first selection objective; it is not a claim that the model is best for every decision cost. The small positive holdout count limits precision of the performance estimate. No threshold tuning was performed against the holdout.

## Final fit and unlabeled test set

After the holdout evaluation, the selected settings were refitted on all 5,807 labeled companies. In that final fit, each base pipeline selected 22 financial features and 12 PCs, retaining at least 95% variance in its selected features. Actual selected names are in `results/final_model_features.json`.

The final model generated 1,012 predictions with 187 positives and 825 negatives, using the course's one-based submission indices and an explicit Index header. These are new predictions, not a reproduction of the original 105-positive submission. No labels were supplied for the course test set, so test predictive metrics cannot be calculated.

## Validation scope

- Complete six-candidate default training/evaluation/prediction command on all supplied rows: passed.
- Eleven regression tests: preprocessing state and batch invariance, negative-correlation filtering, schema/target rejection, estimator cloning, sparse routing, inner stack pipelines, model serialization, metric definitions, disjoint splits, prediction formatting, and compact tuning.
- Every one of the 15 built-in candidates: fitted and predicted on a small synthetic dataset as an API smoke check, distinct from full-data performance evaluation.
- Independent CLI prediction after loading the saved final pipeline: compared byte-for-byte with the recorded test submission.
- Integrated notebook: code cells executed sequentially in a fresh Python process in its default recorded-results mode; the notebook's assertions and rich outputs were captured. A browser/Jupyter UI was not launched.
- Local Markdown links, original-file copy hashes, source compilation, and archive integrity: checked before delivery.

The notebook UI extras and optional XGBoost dependency were not installed or tested. Core numerical package versions were pinned to the actual run environment in requirements.txt. All other model-family smoke checks are API checks, not additional full-data evaluation results.

## Machine-readable artifacts

| File in results/ | Contents |
| --- | --- |
| cv_comparison.csv | Mean and fold SD for recall, precision, F1, average precision, and accuracy. |
| holdout_metrics.json | The one selected-model holdout evaluation. |
| holdout_predictions.csv | Source-row ID, actual label, predicted label, and model score. |
| split_assignment.csv | One row per training company, indicating development or holdout. |
| test_predictions.csv | New final-model binary predictions and one-based indices. |
| final_model_features.json | Final fitted selected financial predictors, component counts, and retained variance. |
| run_summary.json | Candidate list, settings, source hashes, versions, metrics, and runtime. |
| exploratory_cluster_summary.csv | Full-labeled-data group sizes and bankruptcy prevalence; exploratory only. |
| exploratory_cluster_financial_means.csv | Original-feature means for exploratory groups. |
| validation_tests.txt | Detailed automated regression-test output. |
| figures/ | Class distribution, model comparison, holdout, and exploratory PCA/cluster figures. |

The exploratory full-data clustering was generated after model evaluation and is not a validation score. Source data hashes are also recorded in `reports/source_manifest.json`. The fitted model binary was validated locally and is excluded from the distribution; the training command recreates it.
