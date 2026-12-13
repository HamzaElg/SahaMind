"""Reusable classification helpers for the SahaMind Phase 6 experiments."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .feature_engineering import FeatureEngineeringTransformer
from .preprocessing import FeatureFramePreparer, make_preprocessor


class SparseToDense(BaseEstimator, TransformerMixin):
    """Convert a sparse matrix to float32 for dense-only estimators."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if sparse.issparse(X):
            return X.toarray().astype(np.float32, copy=False)
        return np.asarray(X, dtype=np.float32)


def make_classifier(
    model_name: str,
    random_state: int = 42,
    class_weight: str | None = None,
):
    """Return a fresh classifier using the Phase 6 initial settings."""
    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000, C=1.0, class_weight=class_weight, solver="lbfgs", random_state=random_state
        )
    if model_name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=50, class_weight=class_weight, random_state=random_state
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            # Reduced from the suggested 100/15 after a timing check on the
            # full training partition; this keeps the experiment practical.
            n_estimators=50, max_depth=12, min_samples_leaf=10,
            class_weight=class_weight, random_state=random_state, n_jobs=2
        )
    if model_name == "hist_gradient_boosting":
        if class_weight is not None:
            raise ValueError(
                "HistGradientBoostingClassifier does not support class_weight; "
                "use explicit training sample_weight in a separate experiment."
            )
        return HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
            early_stopping=True, random_state=random_state
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def make_classification_pipeline(
    model_name: str,
    numerical_features,
    nominal_features,
    ordinal_features,
    feature_configuration: str = "baseline",
    preprocessing_configuration: str = "standard",
    class_weight: str | None = None,
):
    """Build a complete fresh raw-input -> classifier pipeline."""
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
    steps.append(("classifier", make_classifier(model_name, class_weight=class_weight)))
    return Pipeline(steps)


def binary_metrics(y_true, probabilities, threshold: float = 0.5) -> dict[str, Any]:
    """Calculate threshold and probability metrics without hiding class imbalance."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, predictions, zero_division=0),
        "f2": fbeta_score(y_true, predictions, beta=2, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "brier_score": brier_score_loss(y_true, probabilities),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
        "predicted_positive_pct": float(predictions.mean() * 100),
    }

