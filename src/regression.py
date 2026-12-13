"""Reusable regression helpers for SahaMind Phase 7."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from .classification import SparseToDense
from .feature_engineering import FeatureEngineeringTransformer
from .preprocessing import FeatureFramePreparer, make_preprocessor


class ClippedRegressor:
    """Serializable inference wrapper enforcing the target range policy."""

    def __init__(self, estimator, lower: float = 0.0, upper: float = 30.0):
        self.estimator = estimator
        self.lower = lower
        self.upper = upper

    def fit(self, X, y):
        self.estimator.fit(X, y)
        return self

    def predict_raw(self, X):
        return np.asarray(self.estimator.predict(X), dtype=float)

    def predict(self, X):
        return np.clip(self.predict_raw(X), self.lower, self.upper)


def make_regressor(model_name: str, random_state: int = 42):
    """Return a fresh initial regressor."""
    if model_name == "linear_regression":
        return LinearRegression()
    if model_name == "ridge":
        return Ridge(alpha=1.0, solver="lsqr")
    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=60, max_depth=15, min_samples_leaf=10,
            random_state=random_state, n_jobs=2
        )
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
            early_stopping=True, random_state=random_state
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def make_regression_pipeline(
    model_name: str,
    numerical_features,
    nominal_features,
    ordinal_features,
    feature_configuration: str = "baseline",
    preprocessing_configuration: str = "standard",
):
    """Build a fresh raw-input -> preprocessing -> regressor pipeline."""
    categorical = list(nominal_features) + list(ordinal_features)
    steps = []
    if feature_configuration == "enhanced":
        steps.append(("feature_engineering", FeatureEngineeringTransformer()))
    elif feature_configuration != "baseline":
        raise ValueError("feature_configuration must be baseline or enhanced")
    steps.extend([
        ("categorical_type_preparation", FeatureFramePreparer(categorical)),
        ("preprocessing", make_preprocessor(
            numerical_features, nominal_features, ordinal_features,
            preprocessing_configuration,
        )),
    ])
    if model_name == "hist_gradient_boosting":
        steps.append(("dense_conversion", SparseToDense()))
    steps.append(("regressor", make_regressor(model_name)))
    return Pipeline(steps)


def regression_metrics(y_true, predictions) -> dict[str, float]:
    """Return the requested sample-level regression metrics."""
    y_true = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    error = predictions - y_true
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "mse": float(mean_squared_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "r2": float(r2_score(y_true, predictions)),
        "mean_signed_error": float(error.mean()),
    }
