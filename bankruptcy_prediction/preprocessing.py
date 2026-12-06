"""Transformers whose fitted state is learned only from their training rows."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.utils.validation import check_is_fitted

from .data import validate_features


class FinancialPreprocessor(TransformerMixin, BaseEstimator):
    """Drop constants/redundancy, cap outliers, and standardize power transforms.

    Per-column input scaling stabilizes Yeo–Johnson optimization on large
    financial values. Bounds, scaling, and lambdas are reused at inference.
    """

    def __init__(self, correlation_threshold=0.95, iqr_multiplier=1.5):
        self.correlation_threshold = correlation_threshold
        self.iqr_multiplier = iqr_multiplier

    def fit(self, X, y=None):
        validate_features(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        frame = X.astype(float)
        nonconstant = frame.columns[frame.nunique() > 1]
        if len(nonconstant) == 0:
            raise ValueError("No nonconstant financial predictors remain.")
        corr = frame[nonconstant].corr().abs()
        kept = []
        for name in nonconstant:
            if not kept or not (corr.loc[name, kept] >= self.correlation_threshold).any():
                kept.append(name)
        q1 = frame[kept].quantile(0.25)
        q3 = frame[kept].quantile(0.75)
        spread = q3 - q1
        lower = q1 - self.iqr_multiplier * spread
        upper = q3 + self.iqr_multiplier * spread
        capped = frame[kept].clip(lower=lower, upper=upper, axis=1)
        self.columns_ = list(capped.columns[capped.nunique() > 1])
        if not self.columns_:
            raise ValueError("All predictors became constant after outlier capping.")
        self.lower_ = lower[self.columns_]
        self.upper_ = upper[self.columns_]
        capped = capped[self.columns_]
        self.magnitude_ = capped.abs().max().replace(0, 1)
        self.power_ = PowerTransformer(method="yeo-johnson", standardize=True)
        self.power_.fit(capped / self.magnitude_)
        return self

    def transform(self, X):
        check_is_fitted(self, "power_")
        validate_features(X)
        if set(X.columns) != set(self.feature_names_in_):
            missing = sorted(set(self.feature_names_in_) - set(X.columns))
            extra = sorted(set(X.columns) - set(self.feature_names_in_))
            raise ValueError(f"Feature schema differs: missing={missing}, extra={extra}.")
        capped = X[self.columns_].astype(float).clip(
            lower=self.lower_, upper=self.upper_, axis=1
        )
        values = self.power_.transform(capped / self.magnitude_)
        if not np.isfinite(values).all():
            raise ValueError("Preprocessing produced non-finite values.")
        return pd.DataFrame(values, columns=self.columns_, index=X.index)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "columns_")
        return np.asarray(self.columns_, dtype=object)


class ImportanceSelector(TransformerMixin, BaseEstimator):
    """Keep above-mean forest importance, capped at 50 features by default."""

    def __init__(self, max_features=50, n_estimators=50, random_state=42):
        self.max_features = max_features
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        forest = RandomForestClassifier(
            n_estimators=self.n_estimators, class_weight="balanced",
            random_state=self.random_state, n_jobs=1,
        ).fit(X, y)
        self.importances_ = forest.feature_importances_
        order = np.argsort(-self.importances_, kind="stable")
        selected = [i for i in order if self.importances_[i] >= self.importances_.mean()]
        selected = selected[:self.max_features] or [int(order[0])]
        # Preserve input order so selected columns remain easy to inspect.
        self.indices_ = np.sort(selected)
        self.selected_features_ = self.feature_names_in_[self.indices_]
        return self

    def transform(self, X):
        check_is_fitted(self, "indices_")
        return X.loc[:, self.selected_features_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        return self.selected_features_


def make_pipeline(classifier, random_state=42):
    """A complete raw-feature-to-prediction estimator for use inside CV."""
    return Pipeline([
        ("prepare", FinancialPreprocessor()),
        ("select", ImportanceSelector(random_state=random_state)),
        ("pca", PCA(n_components=0.95, svd_solver="full")),
        ("classifier", classifier),
    ])
