"""Team model families and complete, out-of-fold stacking estimators."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
    RandomForestClassifier, StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from .data import validate_features
from .preprocessing import FinancialPreprocessor, make_pipeline

DEFAULT_MODELS = (
    "dummy", "logistic", "svm", "random_forest", "stacking_elia", "clustered_stacking"
)
ALL_MODELS = (
    "dummy", "logistic", "svm", "knn", "random_forest", "neural_network",
    "decision_tree", "adaboost", "gradient_boosting", "bagging", "naive_bayes",
    "stacking_elia", "stacking_nataly", "stacking_matthew", "clustered_stacking",
)


def base_classifier(name, random_state=42):
    # Small explicit settings replace the original very large/invalid grids.
    choices = {
        "dummy": lambda: DummyClassifier(strategy="most_frequent"),
        "logistic": lambda: LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=random_state
        ),
        "svm": lambda: SVC(
            C=1.0, kernel="rbf", class_weight="balanced", random_state=random_state
        ),
        "knn": lambda: KNeighborsClassifier(n_neighbors=5, weights="distance"),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=100, min_samples_leaf=2, class_weight="balanced",
            random_state=random_state, n_jobs=1,
        ),
        "neural_network": lambda: MLPClassifier(
            hidden_layer_sizes=(32,), alpha=0.01, max_iter=300,
            early_stopping=True, validation_fraction=0.2, n_iter_no_change=15,
            random_state=random_state,
        ),
        "decision_tree": lambda: DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=3, class_weight="balanced", random_state=random_state
        ),
        "adaboost": lambda: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1),
            n_estimators=50, random_state=random_state,
        ),
        "gradient_boosting": lambda: GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=random_state
        ),
        "bagging": lambda: BaggingClassifier(
            estimator=DecisionTreeClassifier(class_weight="balanced"),
            n_estimators=50, max_samples=0.8, random_state=random_state, n_jobs=1,
        ),
        "naive_bayes": lambda: GaussianNB(),
    }
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("Install requirements-optional.txt to use xgboost.") from exc
        return XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            random_state=random_state, n_jobs=1, eval_metric="logloss",
        )
    if name not in choices:
        raise ValueError(f"Unknown model {name!r}.")
    return choices[name]()


def make_stack(family="elia", random_state=42, cv_folds=3):
    """Each base learner includes its own preprocessing inside inner CV."""
    members = {
        "elia": ("logistic", "svm", "neural_network"),
        "nataly": ("logistic", "svm", "random_forest"),
        "matthew": ("knn", "random_forest", "gradient_boosting"),
    }
    if family not in members:
        raise ValueError(f"Unknown stacking family {family!r}.")
    estimators = [
        (name, make_pipeline(base_classifier(name, random_state), random_state))
        for name in members[family]
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=random_state
        ),
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
        stack_method="auto", n_jobs=1,
    )


class ClusteredStackingClassifier(ClassifierMixin, BaseEstimator):
    """Route raw companies to six subgroup ensembles with sparse-group fallbacks.

    Cluster numbers are newly fitted labels, not the original CSV's IDs.
    Label order assigns two groups to each contributor's model family.
    """

    def __init__(self, n_clusters=6, random_state=42, cv_folds=3, min_minority=6):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.min_minority = min_minority

    def fit(self, X, y):
        validate_features(X)
        values = np.asarray(y, dtype=int)
        if set(np.unique(values)) != {0, 1}:
            raise ValueError("Clustered stacking requires both classes globally.")
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        if len(X) < self.n_clusters:
            raise ValueError("There must be at least one training row per cluster.")
        # No target-dependent selector in the cluster router.
        self.router_ = Pipeline([
            ("prepare", FinancialPreprocessor()),
            ("pca", PCA(n_components=0.95, svd_solver="full")),
            ("kmeans", KMeans(
                n_clusters=self.n_clusters, n_init=10, random_state=self.random_state
            )),
        ])
        groups = self.router_.fit_predict(X)
        self.fallback_ = make_pipeline(
            base_classifier("logistic", self.random_state), self.random_state
        ).fit(X, values)
        self.models_ = {}
        summaries = []
        families = ("elia", "elia", "nataly", "nataly", "matthew", "matthew")
        for cluster in range(self.n_clusters):
            mask = groups == cluster
            target = values[mask]
            counts = np.bincount(target, minlength=2)
            family = families[cluster % len(families)]
            if len(target) == 0:
                model, strategy = self.fallback_, "global_logistic_fallback"
            elif np.count_nonzero(counts) == 1:
                model = DummyClassifier(strategy="constant", constant=int(target[0]))
                model.fit(X.loc[mask], target)
                strategy = "single_class_constant"
            elif counts.min() < max(self.min_minority, self.cv_folds) or len(target) < 50:
                model, strategy = self.fallback_, "global_logistic_fallback"
            else:
                model = make_stack(family, self.random_state, self.cv_folds)
                model.fit(X.loc[mask], target)
                strategy = f"stacking_{family}"
            self.models_[cluster] = model
            summaries.append({
                "cluster": cluster, "rows": int(len(target)),
                "bankrupt": int(counts[1]), "strategy": strategy,
            })
        self.cluster_summary_ = pd.DataFrame(summaries)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "models_")
        groups = self.router_.predict(X)
        result = np.zeros((len(X), 2))
        for cluster in np.unique(groups):
            mask = groups == cluster
            model = self.models_[int(cluster)]
            proba = model.predict_proba(X.loc[mask])
            for j, label in enumerate(model.classes_):
                result[mask, int(label)] = proba[:, j]
        return result

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def build_model(name, random_state=42, cv_folds=3):
    if name == "clustered_stacking":
        return ClusteredStackingClassifier(random_state=random_state, cv_folds=cv_folds)
    if name.startswith("stacking_"):
        return make_stack(name.removeprefix("stacking_"), random_state, cv_folds)
    # The baseline intentionally does not learn supervised feature selection.
    if name == "dummy":
        return base_classifier(name, random_state)
    return make_pipeline(base_classifier(name, random_state), random_state)


def tuning_grid(name):
    """Compact, valid grids used only inside development-data CV."""
    grids = {
        "logistic": {"classifier__C": [0.1, 1.0, 10.0]},
        "svm": {"classifier__C": [0.1, 1.0, 10.0], "classifier__kernel": ["rbf", "poly"]},
        "random_forest": {"classifier__min_samples_leaf": [1, 3, 5]},
        "neural_network": {"classifier__alpha": [0.001, 0.01]},
        "knn": {"classifier__n_neighbors": [3, 5, 9]},
        "decision_tree": {"classifier__max_depth": [4, 8, None]},
        "adaboost": {"classifier__n_estimators": [50, 100]},
        "gradient_boosting": {"classifier__max_depth": [2, 3]},
        "bagging": {"classifier__max_samples": [0.5, 0.8]},
        "naive_bayes": {"classifier__var_smoothing": [1e-9, 1e-7]},
        "xgboost": {"classifier__max_depth": [3, 5]},
    }
    return grids.get(name, {})
