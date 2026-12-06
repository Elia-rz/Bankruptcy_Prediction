# What changed from the supplied project

This is an integrated revision of the CS 559 team project, rather than an unchanged archive. The original uploaded files and the earlier archive remain separate. No source upload was overwritten.

## Consolidation and organization

| Before | Cleaned project |
| --- | --- |
| Five overlapping notebooks, repeated imports and model definitions | One walkthrough notebook plus a shared Python package. |
| Notebooks and all CSVs in one directory | Raw inputs in data/raw, historical artifacts in data/reference, report and assignment in reports. |
| Student-specific filenames and inconsistent section names | Descriptive module names; contributor credits retained in README and model families. |
| Three separate implementations of manual stacking | Reusable stacking builder preserving each contributor's base-learner combination. |
| Interactive state and interrupted cells | Importable functions and a command-line entry point with explicit inputs and outputs. |
| Very large duplicated searches | Small valid optional tuning grids, shared by the CLI and notebook. |
| Only historical stored results | Clearly separated new CV results, one selected-model holdout evaluation, figures, and new predictions. |

The original notebooks are not duplicated in this clean repository. Their methods have been integrated into the shared code; the original versions remain in the earlier original-files archive. Historical notebook cell numbers in the earlier evaluation refer to those originals, not the new notebook.

## Behavior and methodological fixes

1. Fit preprocessing on training data and reuse it for validation/test prediction, including outlier bounds, power transforms, feature selection, and PCA.
2. Put the full supervised pipeline inside evaluation folds and inside each stacking base learner's inner folds.
3. Replace in-sample stacking features with out-of-fold predictions.
4. Reserve a stratified holdout before model comparison, then refit on all labeled data only after evaluating the selected development model.
5. Route test companies through the fitted cluster model for the clustered candidate; use explicit constant/global fallbacks for single-class and sparse groups.
6. Distinguish bankruptcy recall, precision, F1, overall accuracy, and average precision consistently.
7. Handle positive and negative high correlation using absolute values. Remove constant columns explicitly; remove the unsupported claim that weak Spearman correlation proves nonlinearity.
8. Scale large financial values before power transformation for numerical stability. Retain 95% PCA variance dynamically rather than imposing nine components.
9. Remove obsolete estimator arguments, missing imports, shared-object refitting, and duplicate dictionary entries. Keep XGBoost optional.
10. Give the new submission file an explicit Index header while retaining one-based course submission row order.

These changes intentionally alter fitted features, cluster memberships, hyperparameters, scores, and predictions. New results do not reproduce or replace the original course submission. The revised workflow is a portfolio refactor of the submitted methods; no claim of original competition performance is made.

## Preserved material

The raw train/test files, original report, original annotated assignment, original cluster CSV, original test-PC CSV, and original submission are copied without changing their bytes, under descriptive paths. `source_manifest.json` records hashes and destinations for all 12 supplied files. The original report's 100% training scores are historical and should be interpreted using the original-project evaluation, not as metrics of this refactor.

No upstream data source or dataset license was invented, no new license was imposed on the team's work, and nothing was pushed to a GitHub remote.
