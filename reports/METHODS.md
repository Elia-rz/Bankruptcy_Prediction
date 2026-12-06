# Methods in the integrated project

## Evaluation order

1. Load the raw labeled and unlabeled datasets. Reject non-numeric, missing, non-finite, or mislabeled inputs. Drop the index and target from predictors.
2. Reserve a fixed stratified 20% holdout with seed 42. It is not used for candidate selection or hyperparameter search.
3. Compare candidate estimators using stratified three-fold CV on the remaining 80%. Each evaluation fold learns its own preprocessing, feature selection, and PCA from its training rows.
4. Choose the model with highest mean development bankruptcy recall, using F1 and average precision as tie breakers. Optional tuning uses small valid grids in the development folds. CV values are selection results, not an unbiased final estimate after selection.
5. Fit the chosen settings on development rows and evaluate the reserved holdout once. Write the confusion matrix and class-1 metrics.
6. Refit the chosen settings on all labeled companies, save the complete estimator, and predict the unlabeled course test set. The final all-data model is distinct from the development model used to measure holdout performance.

Do not repeatedly inspect the holdout while changing model choices or thresholds. The recorded holdout has only about 40 positive examples, so its recall estimate is uncertain. No external test accuracy is available because test labels were not supplied.

## Shared preprocessing

- Remove constant predictors.
- Greedily remove predictors whose absolute Pearson correlation with an already retained predictor is at least 0.95, handling negative redundancy too.
- Fit IQR outlier caps on training rows. Remove predictors that become constant after capping.
- Divide each capped predictor by its training maximum absolute magnitude to stabilize power-transform optimization on very large financial values.
- Fit a Yeo–Johnson power transform with standardization. Its fitted lambdas, caps, column selection, and magnitude scaling are reused for inference. The transformation is not claimed to guarantee normality or demonstrate nonlinearity.
- Fit a 50-tree, class-weighted random forest selector. Retain predictors at or above mean importance, capped at 50, with at least one feature retained.
- Fit full-SVD PCA to retain at least 95% explained variance. The selected feature count and number of PCs are learned per fit, rather than fixed at the historical 18 and nine.

KNN, SVM, neural nets, and other model families all receive consistent fitted representations. The constant baseline bypasses feature selection entirely.

## Integrating the three contributors

The cleaned project preserves three stacking model families:

| Family | Original contributor | Base learners | Meta-learner |
| --- | --- | --- | --- |
| stacking_elia | Elia Rezaeian | Logistic regression, SVM, neural network | Balanced logistic regression |
| stacking_nataly | Nataly Jimenez | Logistic regression, SVM, random forest | Balanced logistic regression |
| stacking_matthew | Matthew Kearney | KNN, random forest, gradient boosting | Balanced logistic regression |

Each base learner is a complete raw-feature pipeline. `StackingClassifier` builds meta-training features using out-of-fold predictions; preprocessing and target-dependent selection are fitted inside each base learner's inner training fold. It then fits the base pipelines on all available training rows for inference. Stack scores combine probabilities or decision functions depending on the learner; the meta-model provides class probabilities. These are model scores, not established calibrated probabilities.

The original model families are retained for attribution, including logistic regression among some base learners. This refactor does not claim strict compliance with the original assignment's non-parametric-base-learner restriction.

## Six-cluster ensemble

`clustered_stacking` fits an unsupervised router consisting of shared financial preprocessing, PCA retaining 95% variance, and six-cluster KMeans. The router has no target-dependent selector. It is fitted only on the outer training portion. Test companies are assigned by this same fitted router.

Within the current fitted cluster labels, the first two groups use Elia's family, the next two Nataly's, and the last two Matthew's. New cluster IDs are arbitrary and are **not** claimed to match the historical CSV labels or the same original companies. A single-class group uses a constant predictor; groups with fewer than six examples of the minority class (or fewer than 50 rows) use a global balanced logistic pipeline fitted on the current training portion. The per-cluster strategy is recorded when this candidate is the selected final model.

Each viable subgroup stack uses its own inner out-of-fold base pipelines. The subgroup partition is fixed by the current outer training router; the whole routed system is evaluated on outer validation/holdout companies. This is not an estimate from fitting and scoring each subgroup on the same rows.

## Model inventory and tuning

All original core model families are supported: logistic regression, SVM, KNN, random forest, neural network, decision tree, AdaBoost, gradient boosting, bagging, and Gaussian naive Bayes. XGBoost is an optional extra and is not imported during default training. The three stacks, routed stack, and constant baseline bring the built-in candidate count to 15.

Defaults compare six candidates, including the routed and Elia stacking approaches. Optional `--models all` compares all 15; `--models xgboost` requires the optional dependency. `--tune` activates compact grids for individual model families. Stacking and routing use the documented fixed settings rather than an exhaustive nested grid. Defaults intentionally differ from the invalid or very large historical parameter grids.

## Definitions

- Bankruptcy recall: TP / (TP + FN), the assignment's “accuracy score.”
- Precision: TP / (TP + FP).
- Overall accuracy: (TP + TN) / N.
- F1: harmonic mean of precision and recall.
- Average precision: a precision-recall ranking summary calculated from class-1 model scores.

Zero precision/recall denominators are recorded as zero. Scores remain separate from hard predictions; no threshold is selected using the holdout. Class weighting is retained where the chosen algorithm supports it. No oversampling or synthetic examples are introduced.

## References

The implementation follows the official scikit-learn descriptions of [stacking](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html), [data leakage and pipelines](https://scikit-learn.org/stable/common_pitfalls.html), and [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).
