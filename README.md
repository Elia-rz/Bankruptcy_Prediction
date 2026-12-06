# Company Bankruptcy Prediction

An integrated machine learning project built from the CS 559 Spring 2024 team submission at Stevens Institute of Technology.

**Elia Rezaeian · Nataly Jimenez · Matthew Kearney**

Predict whether a company will file for bankruptcy using financial ratios, feature transformation and selection, PCA, company clustering, and ensemble models. The dataset contains **5,807 labeled companies and 1,012 unlabeled test companies**, with bankruptcy representing only **3.41%** of the labeled examples.

This version combines the original five notebooks into **one walkthrough and one reusable Python package**. It corrects evaluation and inference problems while retaining the team's model families and original course materials. The full change record is in [CHANGES.md](reports/CHANGES.md).

![Integrated workflow evaluation](results/figures/holdout_evaluation.png)

## Start here

- [Walkthrough notebook](notebooks/01_bankruptcy_prediction.ipynb): inputs, model comparison, clustering, holdout evaluation, and predictions, with recorded outputs.
- [Methods](reports/METHODS.md): preprocessing, stacking, routing, and evaluation boundaries.
- [Verified results](reports/RESULTS.md): new metrics and exactly what was tested.
- [Original course report](reports/original_course_report.docx): unchanged historical submission.

## Project structure

| Path | Purpose |
| --- | --- |
| bankruptcy_prediction/data.py | Read and validate raw financial data. |
| bankruptcy_prediction/preprocessing.py | Training-fitted outlier caps, power transforms, feature selection, and PCA. |
| bankruptcy_prediction/models.py | Core classifiers, all three contributor stacking families, and cluster routing. |
| bankruptcy_prediction/workflow.py | Development CV, optional tuning, selected-model holdout evaluation, final fit, and prediction. |
| bankruptcy_prediction/plots.py | Saved exploratory and evaluation figures. |
| bankruptcy_prediction/__main__.py | Command-line interface. |
| notebooks/ | One integrated walkthrough, using the shared implementation. |
| data/raw/ | Original train/test data under shorter filenames; bytes unchanged. |
| data/reference/ | Original derived CSVs and submission, retained as historical references. |
| reports/ | Original report and assignment, methodology, results, change log, and source manifest. |
| results/ | Recorded new scores, predictions, split assignments, feature metadata, and figures. |
| models/ | Generated saved pipeline, excluded from Git and the download archive. |
| tests/ | Regression tests for preprocessing, stacking, routing, schemas, tuning, and persistence. |

## Run locally

Use **Python 3.12** for the recorded core dependency environment. From the extracted repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m bankruptcy_prediction run
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

The default run compares six candidates, selects by development bankruptcy recall, evaluates one reserved holdout, refits the selected settings on all labeled data, and writes test predictions. It creates `models/best_pipeline.joblib` containing all fitted transformations. The verified default run took about 139 seconds in the execution environment with numerical-library threads limited to one; local runtime varies.

To explore the notebook:

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyterlab
```

The notebook defaults to displaying the recorded results. Its `RUN_TRAINING` flag can launch the same training function used by the CLI. It resolves paths from either the project root or the notebook directory.

## Optional experiments

```bash
# Compare all 15 built-in models, including every contributor's stack.
python -m bankruptcy_prediction run --models all

# Tune a smaller candidate list using valid development CV grids.
python -m bankruptcy_prediction run --models logistic svm random_forest --tune

# Apply the pipeline created by a training run to an unlabeled CSV.
python -m bankruptcy_prediction predict --test data/raw/test.csv --output results/new_predictions.csv

# Run the regression checks.
python -m unittest discover -s tests -v
```

XGBoost is optional and was not installed or executed in the recorded environment:

```bash
python -m pip install -r requirements-optional.txt
python -m bankruptcy_prediction run --models xgboost
```

Commands overwrite the named `results/` outputs. Use `--output results/my_experiment --model-dir models/my_experiment` to keep a separate run. Repeatedly adapting settings after inspecting the holdout would compromise its independence.

## Recorded results

The six-candidate default run used seed 42, **4,645 development rows**, three-fold stratified CV, and a reserved **1,162-row holdout containing 40 bankrupt companies**. Tuning was disabled for this run.

| Candidate | Mean CV recall | Mean CV precision | Mean CV F1 |
| --- | ---: | ---: | ---: |
| stacking_elia | 88.0% | 15.2% | 0.259 |
| logistic | 85.5% | 15.8% | 0.267 |
| svm | 79.8% | 17.3% | 0.284 |
| clustered_stacking | 63.2% | 16.5% | 0.262 |
| random_forest | 17.1% | 50.5% | 0.255 |
| dummy | 0.0% | 0.0% | 0.000 |

**Selected model: stacking_elia**, combining logistic regression, SVM, and a neural network through a logistic meta-model. Each base learner includes preprocessing within its inner CV folds.

| Selected-model holdout metric | Value |
| --- | ---: |
| Bankruptcy recall | 90.0% (36/40) |
| Precision | 19.7% |
| F1 | 0.323 |
| Overall accuracy | 87.0% |
| Average precision | 0.575 |
| False positives | 147 |
| False negatives | 4 |

Selection prioritizes recall to follow the course objective. It therefore trades many false positives for fewer missed bankruptcies. A model that always predicts zero would have very high overall accuracy but zero bankruptcy recall. These measurements come from the **new refactored workflow**, not the original report's training-set 100% scores. The holdout has limited positive support; no external predictive validation is claimed.

The final all-data model generates **1,012 new test predictions** (187 positive). No test accuracy is reported because the labels were not supplied. New predictions differ from the historical submission. The final base pipelines selected 22 financial features and 12 PCs in this run; counts can change when training rows or settings change.

## Team contributions

| Contributor | Original work integrated here |
| --- | --- |
| Elia Rezaeian | Cluster-0/1 logistic–SVM–neural stacking; reusable model tuning; whole-dataset model comparison. |
| Nataly Jimenez | Cluster-2 logistic–SVM–forest stacking and random forest CV. |
| Matthew Kearney | Cluster-4/5 KNN/forest/boosting experiments and whole-dataset forest CV. |
| Team | Preparation, clustering, interpretation, final test prediction, and report. |

The family names `stacking_elia`, `stacking_nataly`, and `stacking_matthew` preserve credit. New cluster numbers are recomputed and do not identify the same companies as the original cluster CSV. Refactoring and new measurements are documented separately from the original course work.

## Scope and provenance

The original source files are traceable in [source_manifest.json](reports/source_manifest.json). Raw data, reference CSVs, report, and assignment are preserved without changing their contents. The original notebooks were consolidated into shared modules and are not duplicated here; their unchanged copies remain in the earlier archive. The original-project review is retained in [ORIGINAL_PROJECT_REVIEW.md](reports/ORIGINAL_PROJECT_REVIEW.md).

The upstream dataset citation and redistribution terms were not supplied; no dataset origin or new license is asserted. This is a course-project refactor with a held-out internal evaluation. It is not an independently validated financial-risk product.

## GitHub

Suggested repository name: `company-bankruptcy-prediction`.

Suggested description:

> Company bankruptcy prediction using financial data, feature engineering, PCA, clustering, model comparison, and ensemble stacking. Includes a reproducible workflow and holdout evaluation.

Extract the archive and upload **this folder's contents**, including its subfolders and `.gitignore`, to the repository root. No GitHub remote was created or changed during preparation.
