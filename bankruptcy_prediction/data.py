"""Read the course datasets without changing their financial feature names."""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "Bankrupt?"


def load_training(path):
    frame = pd.read_csv(Path(path))
    if TARGET not in frame:
        raise ValueError(f"Training CSV must contain {TARGET!r}.")
    if frame[TARGET].isna().any() or not frame[TARGET].isin([0, 1]).all():
        raise ValueError("Training labels must be non-missing zeros and ones.")
    y = frame[TARGET].astype(int)
    X = frame.drop(columns=[TARGET, "Index"], errors="ignore")
    validate_features(X)
    if y.nunique() != 2:
        raise ValueError("The training dataset must contain both classes.")
    return X, y


def load_test(path):
    frame = pd.read_csv(Path(path))
    if TARGET in frame:
        raise ValueError("Expected an unlabeled test CSV without Bankrupt?.")
    X = frame.drop(columns=["Index"], errors="ignore")
    validate_features(X)
    return X


def validate_features(X):
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("Features must be a non-empty pandas DataFrame.")
    if X.columns.duplicated().any():
        raise ValueError("Feature names must be unique.")
    if TARGET in X or "Index" in X:
        raise ValueError("Remove the target and index before fitting a model.")
    try:
        values = X.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All financial predictors must be numeric.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Financial predictors must be finite and non-missing.")
