# Review of the original submission (before integration)

The text below evaluates the five original notebooks. It is retained as background for the refactor. Original cell references and execution defects do not describe the corrected shared implementation. See CHANGES.md and METHODS.md for the integrated version; see RESULTS.md for actual new measurements.

# Project evaluation

## Assessment

This is a substantial exploratory machine learning course project. It demonstrates feature processing, dimensionality reduction, clustering, model comparison, hyperparameter tuning, ensemble construction, visualization, and awareness of class imbalance. Elia's reusable model and parameter functions, use of stratified folds, and explicit bankruptcy-recall comparisons are useful evidence of applied ML skills.

The strongest limitation is evaluation validity. The submitted 100% stacking results measure fit on training observations. They cannot support a claim of 100% performance on unseen companies. The separate test preprocessing and absence of supplied test labels further limit generalization claims. This is suitable as an honestly documented course-project archive; the current evidence does not establish a reliable deployed prediction system.

This review uses the supplied code, saved outputs, report, assignment, and CSV contents. It does not assign a course grade or reproduce training. Cell references below are **zero-based notebook cell indices**, not the mutable execution counts displayed by Jupyter.

## Verified data inventory

| Artifact | Rows | Columns | Detail |
| --- | ---: | ---: | --- |
| train_data.csv | 5,807 | 97 | Index, target, and 95 predictors; 5,609 zeros and 198 ones. |
| test_data.csv | 1,012 | 96 | Index and 95 predictors; no target. |
| Section1&2(Clusters).csv | 5,807 | 12 | Nine PCs, Cluster, Bankrupt?, and Predicted_Cluster. |
| pca.csv | 1,012 | 9 | Test PC scores, not a serialized fitted PCA transformer. |
| Group3_WS1_Results.csv | 1,012 | 2 | Unnamed index column plus binary prediction; indices 1–1,012, 907 zeros and 105 ones. |

No empty CSV fields were found. This does not establish absence of all possible data-quality problems.

The supplied derived CSV has these **predicted-cluster** memberships:

| Predicted cluster | Companies | Bankrupt companies |
| --- | ---: | ---: |
| 0 | 1,233 | 48 |
| 1 | 545 | 10 |
| 2 | 1,264 | 3 |
| 3 | 848 | 0 |
| 4 | 702 | 137 |
| 5 | 1,215 | 0 |

Some saved Section 2 outputs give different memberships, such as 1,231 rows in predicted cluster 0 and 1,265 in predicted cluster 2. The supplied CSV and notebook outputs therefore do not consistently describe the same execution state.

## Main findings

### 1. Stacking fits and scores on the same observations — high impact

Elia cells 13 and 19, Nataly cells 6–7, Matthew cells 10–22, and Section 5 cell 31 fit the base learners on subgroup data and predict those same rows. The meta-learner is then fitted on those in-sample predictions. Several notebooks also score the meta-learner on that same matrix.

This lets overfitted base predictions flow into the meta-model and makes the perfect scores optimistic. A future corrected experiment should generate out-of-fold base predictions for meta-model training and evaluate the complete ensemble on an untouched outer fold or holdout. Any preprocessing, feature selection, and clustering used by that system must also be learned within the training portion of each evaluation split.

### 2. Training and test preprocessing use different fitted transformations — high impact

Section 5 cells 18–24 recompute test-set outlier bounds and call `fit_transform` separately for the power transformation, scaling, and PCA. Section 2 learned those operations on training data. The same PC column names therefore need not represent the same directions, signs, or numeric mapping.

This is a train/test feature-space mismatch and use of the test distribution during fitting, even without test labels. A future implementation should retain the training preprocessing objects and bounds, then apply their `transform` operations and the identical selected-column order to the test data. The supplied `pca.csv` contains coordinates only and cannot replace the fitted transformer.

### 3. Whole-dataset preprocessing and selection precede cross-validation — high impact

Section 2 learns transformations and a target-dependent random forest selector from the whole labeled dataset before later notebooks perform cross-validation on the derived CSV. Validation-fold information has already influenced the representation; target-dependent selection is especially consequential. Elia also tunes on the whole dataset and subsequently evaluates chosen settings on it without an independent outer evaluation.

The existing CV scores are recorded exploratory estimates. For a defensible final estimate, put fitted preprocessing and selection inside evaluation folds, and isolate tuning with nested CV or a separate holdout.

### 4. Bankruptcy recall and overall accuracy are mixed — high impact

The assignment's `TT / (TT + TF)` is positive-class recall, not overall accuracy. Predicting zero for every training row already yields **96.59% overall accuracy with 0% bankruptcy recall**.

- Nataly's cell 9 saved combined confusion matrix is `[[5576, 33], [157, 41]]`. It implies **20.71% bankruptcy recall** and **96.73% overall accuracy**. The report's rounded 97% CV figure reflects overall accuracy, not the assignment recall metric.
- Matthew's cells 11, 15, and 19 state a ratio near 80.5%, but the adjacent saved matrices are `[[565, 0], [0, 137]]`, which imply 100% training recall and accuracy. Approximately 80.5% is the non-bankrupt share of that subgroup, `565 / 702`; it is not bankruptcy recall from those matrices.
- Elia's final markdown records SVM matrix `[[5191, 418], [49, 149]]`: pooled recall is **75.25%**, overall accuracy **91.96%**, and precision **26.28%**. The recorded mean-fold recall is approximately 75.22%; averaging folds can differ slightly from pooled recall. The false-positive cost should be considered alongside recall.
- Section 5's saved logistic regression matrix has 44 true positives out of 48, while the report lists 36/48 for the earlier cluster-0 LR model. Those values should not be presented as one independently reproduced result.

A future results table should consistently report class-1 recall, precision, F1, a precision-recall summary, and the confusion matrix on unseen observations. F1 is the harmonic mean of precision and recall; it does not itself guarantee good performance on both classes.

### 5. The test workflow uses one subgroup model for every company — high impact

Section 5 cells 30–32 train on predicted cluster 0 and apply that ensemble to all test rows without predicting test cluster membership or routing to the other subgroup models. The assignment's described subgroup pipeline instead calls for routing companies to subgroup-specific models.

Applying one selected subgroup model globally may be an intentional simplification, but it needs its own independent validation. The report's choice of a 100% training score does not provide that validation.

## Execution and reproducibility findings

| Location | Finding | Consequence |
| --- | --- | --- |
| Elia cell 11 | Saved `KeyboardInterrupt` inside the tuning call. | The returned `best_model_0` assignment is not established by that interrupted call in a fresh kernel; subsequent cells rely on it. |
| Elia cell 19 | Reads cluster-0 best-model entries despite having computed `best_model_1`; fits `LR_0`, `SVM_0`, and `NN_0` on cluster 1 again. | Cluster-specific tuning is not used as described, and shared estimator objects are mutated by refitting. |
| Nataly cells 0 and 5 | `SVC` is used but never imported in this notebook. | A fresh kernel would reach a `NameError` at that call if execution reaches it. |
| Elia parameter grids | Broad Cartesian products combine solver/penalty choices that are not all valid; elastic-net choices lack `l1_ratio`. | Many candidate fits fail or are invalid even in an otherwise compatible environment. |
| Elia tuning cells | The first forest grid alone has 2,160 parameter combinations, or 6,480 three-fold fits before refitting. | Exhaustive searches are expensive; this is consistent with a practical interruption risk, though it does not establish why the saved run was interrupted. |
| Several estimator arguments | Includes legacy `base_estimator`, `base_estimator__max_depth`, `max_features='auto'`, and `penalty='none'`. | Compatibility depends on package versions; no original environment was supplied. The new unpinned requirements do not resolve these issues. |
| Elia cell 35 | `Bagging` appears twice in one dictionary. | Python keeps only the last entry, silently dropping the earlier configuration. |
| Saved outputs | Overflow, convergence, and sparse-class fold warnings are present; some key result cells have no outputs. | Results need a clean, documented rerun before being represented as reproducible. |
| Elia cell 14 | Writes a meta-learner joblib file, but no fitted model files were supplied. | The repository archives code and output data, not a complete saved inference pipeline. |

## Feature preparation and assignment alignment

- **Positive:** The notebook performs transformations and selects 18 financial features before using nine PCs; the saved component-count output identifies nine as sufficient for the stated 95% threshold. Clustering excludes the target from its direct input and uses six groups, satisfying the minimum group count for three members.
- **Nonlinearity:** Section 2 cell 19 treats low absolute Spearman correlation with the binary target as evidence of nonlinearity. Weak rank correlation does not establish a nonlinear relationship. Constant columns also produce undefined correlations, so treating their exclusion as proof of linearity is incorrect.
- **Correlation filtering:** Section 2 cell 23 checks `correlation > 0.95`, rather than `abs(correlation) >= 0.95` as the assignment specifies. Strong negative correlations are not handled by that condition. The selection helper uses Pearson correlation by default, while the nearby visualization uses Spearman correlation.
- **Normality:** The saved Section 2 output reports 52 of 77 retained preselection features still failing the normality test after transformation. Applying Yeo–Johnson does not establish that all features became normal. This remains an assignment-compliance issue, though many of the explored classifiers do not require normally distributed predictors.
- **Stacking model types:** The assignment requests three non-parametric base models, while Elia and Nataly include logistic regression among their base learners. That is a course-rule mismatch, separate from whether logistic regression can be useful in an ensemble.
- **Sparse and single-class groups:** Predicted cluster 2 has only three bankrupt companies, yet Nataly's tuning requests five folds. Saved warnings reflect the insufficient minority count. Clusters 3 and 5 contain no positive examples, so they cannot support a measured positive-class recall or a standard two-class subgroup model. Matthew uses ordinary 29-fold KFold in Section 4; it does not enforce class proportions.
- **Cluster interpretation:** The plots describe separation in PC space. Interpreting clusters through original financial measures or PCA loadings would make their business meaning clearer. Six groups are supported partly by visual elbow inspection and partly by team workload, rather than a documented stability analysis.
- **Provenance:** The upstream dataset citation, its redistribution terms, the original environment, and an instructor-scored test result were not supplied. No test accuracy can be computed from the unlabeled test data and the prediction file alone.

## Skills demonstrated and useful next steps

Elia's notebook demonstrates broad familiarity with scikit-learn estimators, reusable tuning functions, class weighting, stratified cross-validation, and confusion-matrix analysis. The team's work also demonstrates collaborative decomposition and visual exploration.

For a future separate revision, the most useful priorities are:

1. Learn evaluation boundaries: split before fitting preprocessing, use out-of-fold stacking inputs, and reserve an outer evaluation for the final model.
2. Use one fitted preprocessing/inference pipeline so training and test data share the same transformation.
3. Design smaller, valid, model-specific search spaces and test them on a small run before launching large searches.
4. Restart the kernel and run notebooks from top to bottom, with explicit imports and no dependence on earlier interactive state.
5. Keep one consistent results table with dataset/split, minority support, recall, precision, F1, and confusion matrices; distinguish saved historical results from newly validated ones.

These are recommendations only. None of these code or methodology changes were applied to the preserved project.
