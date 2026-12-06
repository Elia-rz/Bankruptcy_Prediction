"""Regression tests for leakage boundaries, routing, schemas, and persistence."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import make_classification

from bankruptcy_prediction.data import load_training
from bankruptcy_prediction.models import ClusteredStackingClassifier, build_model
from bankruptcy_prediction.preprocessing import FinancialPreprocessor
from bankruptcy_prediction.workflow import metrics, run_experiment, write_predictions


def sample_frame(rows=120):
    X, y = make_classification(
        n_samples=rows, n_features=6, n_informative=4, n_redundant=0,
        weights=[0.8, 0.2], random_state=17,
    )
    return pd.DataFrame(X, columns=[f"feature_{i}" for i in range(6)]), y


class PreprocessingTests(unittest.TestCase):
    def test_inference_uses_training_state_and_is_batch_invariant(self):
        X, y = sample_frame()
        prepare = FinancialPreprocessor().fit(X.iloc[:90], y[:90])
        lambdas = prepare.power_.lambdas_.copy()
        bounds = prepare.upper_.copy()
        alone = prepare.transform(X.iloc[[90]]).to_numpy()
        batch = prepare.transform(X.iloc[90:]).iloc[[0]].to_numpy()
        np.testing.assert_allclose(alone, batch)
        extreme = X.iloc[90:].copy() * 10000
        self.assertTrue(np.isfinite(prepare.transform(extreme)).all().all())
        np.testing.assert_array_equal(lambdas, prepare.power_.lambdas_)
        pd.testing.assert_series_equal(bounds, prepare.upper_)

    def test_rejects_target_and_missing_features_and_accepts_column_reordering(self):
        X, y = sample_frame()
        with self.assertRaises(ValueError):
            FinancialPreprocessor().fit(X.assign(**{"Bankrupt?": y}))
        prepare = FinancialPreprocessor().fit(X)
        with self.assertRaises(ValueError):
            prepare.transform(X.drop(columns=[X.columns[0]]))
        np.testing.assert_allclose(
            prepare.transform(X), prepare.transform(X[X.columns[::-1]])
        )

    def test_negative_correlation_and_constants_are_removed(self):
        X, _ = sample_frame()
        X["negative_duplicate"] = -X["feature_0"]
        X["constant"] = 7.0
        prepare = FinancialPreprocessor().fit(X)
        self.assertNotIn("negative_duplicate", prepare.columns_)
        self.assertNotIn("constant", prepare.columns_)


class EstimatorTests(unittest.TestCase):
    def test_all_model_definitions_clone_without_shared_fitted_state(self):
        from bankruptcy_prediction.models import ALL_MODELS
        for name in ALL_MODELS:
            original = build_model(name)
            copied = clone(original)
            self.assertIsNot(original, copied)

    def test_complete_pipeline_serialization_and_submission_order(self):
        X, y = sample_frame()
        model = build_model("logistic").fit(X, y)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pipeline.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            np.testing.assert_array_equal(model.predict(X), restored.predict(X))
            predicted = write_predictions(restored, X.iloc[:5], Path(temp) / "pred.csv")
            self.assertEqual(predicted["Index"].tolist(), [1, 2, 3, 4, 5])

    def test_sparse_cluster_fallback_covers_every_row(self):
        X, y = sample_frame()
        model = ClusteredStackingClassifier(
            n_clusters=3, min_minority=999, random_state=7
        ).fit(X, y)
        probs = model.predict_proba(X)
        self.assertEqual(probs.shape, (len(X), 2))
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        self.assertEqual(int(model.cluster_summary_["rows"].sum()), len(X))
        self.assertTrue(set(model.cluster_summary_["strategy"]) <= {
            "single_class_constant", "global_logistic_fallback"
        })

    def test_stacking_learns_from_raw_data_with_inner_pipelines(self):
        X, y = sample_frame()
        model = build_model("stacking_nataly", cv_folds=2).fit(X, y)
        self.assertTrue(all("prepare" in base.named_steps for base in model.estimators_))
        self.assertEqual(model.predict(X.iloc[:4]).shape, (4,))


class EvaluationTests(unittest.TestCase):
    def test_recall_is_distinct_from_accuracy(self):
        actual = np.array([0] * 9 + [1])
        result = metrics(actual, np.zeros(10), np.zeros(10))
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["accuracy"], 0.9)

    def test_end_to_end_has_disjoint_splits_and_valid_predictions(self):
        X, y = sample_frame()
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            X.assign(**{"Bankrupt?": y}).to_csv(temp / "train.csv", index=False)
            X.iloc[:7].to_csv(temp / "test.csv", index=False)
            summary = run_experiment(
                temp / "train.csv", temp / "test.csv", temp / "results", temp / "models",
                model_names=["logistic"], cv_folds=2, make_plots=False,
            )
            assignment = pd.read_csv(temp / "results/split_assignment.csv")
            heldout = pd.read_csv(temp / "results/holdout_predictions.csv")
            self.assertEqual(assignment["source_row"].nunique(), len(X))
            expected = set(assignment.loc[assignment["split"] == "holdout", "source_row"])
            self.assertEqual(expected, set(heldout["source_row"]))
            self.assertEqual(summary["development_rows"] + summary["holdout_rows"], len(X))
            self.assertEqual(summary["test_rows"], 7)
            self.assertTrue((temp / "models/best_pipeline.joblib").exists())
            self.assertFalse(summary["test_labels_available"])

    def test_invalid_labels_are_rejected(self):
        X, y = sample_frame()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.csv"
            X.assign(**{"Bankrupt?": np.where(y == 1, 2, 0)}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_training(path)

    def test_compact_tuning_finishes_before_holdout_evaluation(self):
        X, y = sample_frame()
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            X.assign(**{"Bankrupt?": y}).to_csv(temp / "train.csv", index=False)
            X.iloc[:7].to_csv(temp / "test.csv", index=False)
            summary = run_experiment(
                temp / "train.csv", temp / "test.csv", temp / "results", temp / "models",
                model_names=["logistic"], cv_folds=2, tune=True, make_plots=False,
            )
            self.assertTrue(summary["tuning_enabled"])
            self.assertIn(summary["all_candidate_parameters"]["logistic"]["classifier__C"],
                          [0.1, 1.0, 10.0])


if __name__ == "__main__":
    unittest.main()
