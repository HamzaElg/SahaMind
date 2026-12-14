"""Simple reusable preprocessing factories for SahaMind.

The returned objects are unfitted. Fit them inside the training fold of a
future model pipeline. Categorical features are intentionally one-hot encoded
in the baseline, including ordinal features, because the BRFSS categories do
not imply equal numerical distances and income has substantial missingness.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin


def prepare_feature_frame(frame, categorical_features: Sequence[str]):
    """Copy a feature frame and normalize categorical missing values.

    Pandas ``pd.NA`` can be ambiguous for some scikit-learn versions. This
    keeps categorical values consistently object-typed and represents missing
    observations as NumPy ``nan`` for the imputer.
    """
    prepared = frame.copy()
    for name in categorical_features:
        # Force object dtype before replacing pandas ``pd.NA``. Without this
        # step, nullable integer/string columns may preserve ``pd.NA`` and
        # newer sklearn imputers cannot evaluate its boolean value.
        prepared[name] = prepared[name].astype(object)
        prepared[name] = prepared[name].where(prepared[name].notna(), np.nan)
        prepared[name] = prepared[name].map(lambda value: np.nan if pd.isna(value) else str(value))
    return prepared


class FeatureFramePreparer(BaseEstimator, TransformerMixin):
    """Make categorical columns safe for the existing ColumnTransformer."""

    def __init__(self, categorical_features: Sequence[str]):
        self.categorical_features = list(categorical_features)

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return prepare_feature_frame(X, self.categorical_features)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray(input_features, dtype=object)


def _categorical_pipeline() -> Pipeline:
    """Return a fresh missing-category plus one-hot pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True,
                    dtype=np.float32,
                ),
            ),
        ]
    )


def make_preprocessor(
    numerical_features: Sequence[str],
    nominal_features: Sequence[str],
    ordinal_features: Sequence[str],
    config: str = "standard",
) -> ColumnTransformer:
    """Create a fresh, unfitted ColumnTransformer.

    Parameters
    ----------
    numerical_features, nominal_features, ordinal_features:
        Explicit feature allowlists. Ordinal features are one-hot encoded in
        this initial baseline rather than treated as equally spaced numbers.
    config:
        ``standard``, ``robust`` or ``tree``. The tree configuration leaves
        numerical values unscaled after median imputation.
    """
    if config not in {"standard", "robust", "tree"}:
        raise ValueError("config must be 'standard', 'robust' or 'tree'")

    numerical_steps = [("imputer", SimpleImputer(strategy="median"))]
    if config == "standard":
        numerical_steps.append(("scaler", StandardScaler()))
    elif config == "robust":
        numerical_steps.append(("scaler", RobustScaler()))

    categorical_features = list(nominal_features) + list(ordinal_features)
    return ColumnTransformer(
        transformers=[
            ("numerical", Pipeline(numerical_steps), list(numerical_features)),
            ("categorical", _categorical_pipeline(), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_ordinal_demo_preprocessor(
    ordinal_features: Sequence[str], category_orders: Sequence[Sequence[object]]
) -> ColumnTransformer:
    """Create a safe ordinal-encoding demonstration.

    Missing and unseen values receive -1, so they are not interpreted as a
    meaningful ordered rank. This is separate from the baseline factories.
    """
    if len(ordinal_features) != len(category_orders):
        raise ValueError("Each ordinal feature needs one category order")
    return ColumnTransformer(
        transformers=[
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[list(order) for order in category_orders],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                list(ordinal_features),
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
