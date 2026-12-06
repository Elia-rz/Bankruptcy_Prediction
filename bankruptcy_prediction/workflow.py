"""Model selection on development data, one holdout evaluation, then final fit."""

import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, make_scorer,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_validate, train_test_split,
)

from .data import load_test, load_training
from .models import DEFAULT_MODELS, build_model, tuning_grid

SCORING = {
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "average_precision": "average_precision", "accuracy": "accuracy",
}


def prediction_scores(model, X):
    """Return class-1 probabilities when available, otherwise decision scores."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = list(model.classes_)
        return proba[:, classes.index(1)] if 1 in classes else np.zeros(len(X))
    return np.asarray(model.decision_function(X))


def metrics(y, predicted, scores):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "rows": int(len(y)), "positive_rows": int(np.asarray(y).sum()),
    }


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, default=str) + "\n")


def describe_features(model):
    """Record the actual fitted representation instead of claiming nine PCs."""
    if hasattr(model, "named_steps") and "select" in model.named_steps:
        steps = model.named_steps
        return {
            "selected_financial_features": list(steps["select"].selected_features_),
            "principal_components": int(steps["pca"].n_components_),
            "explained_variance": float(steps["pca"].explained_variance_ratio_.sum()),
        }
    if hasattr(model, "named_estimators_"):
        return {name: describe_features(base) for name, base in model.named_estimators_.items()}
    if hasattr(model, "models_"):
        return {f"cluster_{name}": describe_features(base) for name, base in model.models_.items()}
    return {"representation": "raw inputs; no supervised feature selector"}


def write_predictions(model, X_test, path):
    """Keep the course submission's one-based row order, with an explicit index."""
    predictions = pd.DataFrame({
        "Index": np.arange(1, len(X_test) + 1),
        "Bankrupt?": np.asarray(model.predict(X_test), dtype=int),
    })
    if not predictions["Bankrupt?"].isin([0, 1]).all():
        raise ValueError("A classifier produced a non-binary prediction.")
    predictions.to_csv(path, index=False)
    return predictions


def run_experiment(
    train_path, test_path, output_dir="results", model_dir="models",
    model_names=DEFAULT_MODELS, cv_folds=3, holdout_size=0.2,
    random_state=42, tune=False, make_plots=True,
):
    """Compare candidates on CV recall; touch holdout only after selection.

    The final stored model is refitted on all labeled data only after the
    selected development model has been evaluated on the reserved holdout.
    """
    started = time.monotonic()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    X, y = load_training(train_path)
    X_test = load_test(test_path)
    if set(X.columns) != set(X_test.columns):
        raise ValueError("Training/test financial schemas differ.")
    X_test = X_test.loc[:, X.columns]
    dev_ids, holdout_ids = train_test_split(
        np.arange(len(y)), test_size=holdout_size, stratify=y, random_state=random_state
    )
    X_dev, y_dev = X.iloc[dev_ids], y.iloc[dev_ids]
    X_holdout, y_holdout = X.iloc[holdout_ids], y.iloc[holdout_ids]
    if cv_folds < 2 or y_dev.value_counts().min() < cv_folds * 2:
        raise ValueError("Use at least two CV folds and enough minority rows for nested stacking.")
    # Baseline is always included exactly once.
    names = list(dict.fromkeys(["dummy", *model_names]))
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    rows, fitted_choices, parameters = [], {}, {}
    for name in names:
        print(f"Comparing {name} on {cv_folds} development folds...", flush=True)
        model = build_model(name, random_state=random_state, cv_folds=cv_folds)
        grid = tuning_grid(name) if tune else {}
        if grid:
            search = GridSearchCV(
                model, grid, scoring=SCORING, refit="recall", cv=cv,
                n_jobs=1, error_score="raise",
            ).fit(X_dev, y_dev)
            row = {"model": name}
            for metric in SCORING:
                row[f"cv_{metric}"] = float(search.cv_results_[f"mean_test_{metric}"][search.best_index_])
                row[f"cv_{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][search.best_index_])
            fitted_choices[name] = clone(search.best_estimator_)
            parameters[name] = search.best_params_
        else:
            scored = cross_validate(
                model, X_dev, y_dev, cv=cv, scoring=SCORING, n_jobs=1,
                error_score="raise",
            )
            row = {"model": name}
            for metric in SCORING:
                row[f"cv_{metric}"] = float(np.mean(scored[f"test_{metric}"]))
                row[f"cv_{metric}_std"] = float(np.std(scored[f"test_{metric}"]))
            fitted_choices[name], parameters[name] = model, {}
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "cv_comparison.csv", index=False)
    comparison = pd.DataFrame(rows).sort_values(
        ["cv_recall", "cv_f1", "cv_average_precision"], ascending=False,
        kind="stable",
    ).reset_index(drop=True)
    comparison.to_csv(out / "cv_comparison.csv", index=False)
    winner = comparison.iloc[0]["model"]
    print(f"Selected {winner}; evaluating the reserved holdout once...", flush=True)
    selected = clone(fitted_choices[winner]).fit(X_dev, y_dev)
    predicted = selected.predict(X_holdout)
    scores = prediction_scores(selected, X_holdout)
    heldout = metrics(y_holdout, predicted, scores)
    write_json(out / "holdout_metrics.json", {"model": winner, **heldout})
    pd.DataFrame({
        "source_row": holdout_ids, "actual": y_holdout.to_numpy(),
        "predicted": predicted, "score": scores,
    }).to_csv(out / "holdout_predictions.csv", index=False)
    pd.DataFrame({
        "source_row": np.arange(len(X)),
        "split": np.where(np.isin(np.arange(len(X)), holdout_ids), "holdout", "development"),
    }).to_csv(out / "split_assignment.csv", index=False)
    print("Refitting the selected model on all labeled rows for test prediction...", flush=True)
    final = clone(fitted_choices[winner]).fit(X, y)
    joblib.dump(final, model_dir / "best_pipeline.joblib")
    write_json(out / "final_model_features.json", describe_features(final))
    predictions = write_predictions(final, X_test, out / "test_predictions.csv")
    if hasattr(final, "cluster_summary_"):
        final.cluster_summary_.to_csv(out / "final_cluster_strategies.csv", index=False)
    environment = {name: version(name) for name in [
        "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib"
    ]}
    environment["python"] = platform.python_version()
    summary = {
        "selected_model": winner, "selection_metric": "development CV bankruptcy recall",
        "tie_breakers": ["f1", "average_precision"], "random_state": random_state,
        "cv_folds": cv_folds, "holdout_fraction": holdout_size,
        "training_rows": len(X), "development_rows": len(X_dev),
        "holdout_rows": len(X_holdout), "test_rows": len(X_test),
        "candidate_models": names, "tuning_enabled": tune,
        "chosen_parameters": parameters[winner], "all_candidate_parameters": parameters,
        "holdout_metrics": heldout,
        "test_positive_predictions": int(predictions["Bankrupt?"].sum()),
        "test_labels_available": False,
        "source_sha256": {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                          for p in [train_path, test_path]},
        "environment": environment,
        "model_class": type(final).__name__,
    }
    if make_plots:
        from .plots import save_figures
        save_figures(X, y, comparison, y_holdout, predicted, scores, out, random_state)
    summary["elapsed_seconds"] = round(time.monotonic() - started, 2)
    write_json(out / "run_summary.json", summary)
    print(f"Finished. Results: {out.resolve()}", flush=True)
    return summary
