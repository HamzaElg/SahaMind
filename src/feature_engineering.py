"""Deterministic, target-free feature engineering for SahaMind.

The transformer preserves the original predictors and appends a small set of
interpretable exploratory features. It learns no statistics, so fitting it on
the training partition documents the intended sklearn-compatible interface.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


CHRONIC_FEATURES = ["CVDINFR4", "ASTHMA3", "DIABETE4", "BPHIGH6", "HAVARTH4"]

ENGINEERED_FEATURES = [
    "sleep_category",
    "sleep_deviation",
    "chronic_condition_count",
    "low_income",
    "unemployment",
    "financial_healthcare_barrier",
    "physical_health_category",
    "frequent_physical_distress",
    "bmi_category",
    "log1p__DRNKWK3",
    "log1p__FRUTSU1",
    "log1p__VEGESU1",
    "short_sleep_low_income",
    "physical_distress_inactivity",
]


ENGINEERED_METADATA = [
    {
        "feature_name": "sleep_category",
        "source_variables": "SLEPTIM1",
        "formula_or_rule": "short=1–6; reference=7–9; long=10–24 hours",
        "statistical_type": "ordinal",
        "missing_value_policy": "Missing SLEPTIM1 remains missing",
        "justification": "Simplified exploratory sleep grouping",
        "limitations": "Exploratory boundaries, not universal clinical recommendations",
    },
    {
        "feature_name": "sleep_deviation",
        "source_variables": "SLEPTIM1",
        "formula_or_rule": "abs(SLEPTIM1 - 8)",
        "statistical_type": "numerical",
        "missing_value_policy": "Missing SLEPTIM1 remains missing",
        "justification": "Distance from a simple reference point",
        "limitations": "Reference of 8 hours is a modeling simplification",
    },
    {
        "feature_name": "chronic_condition_count",
        "source_variables": ", ".join(CHRONIC_FEATURES),
        "formula_or_rule": "Count code 1 Yes; require all five responses known",
        "statistical_type": "numerical",
        "missing_value_policy": "Missing if any source response is missing/unknown",
        "justification": "Exploratory burden of confirmed reported conditions",
        "limitations": "Not a validated severity score; pregnancy/borderline codes are not counted",
    },
    {
        "feature_name": "low_income",
        "source_variables": "INCOME3",
        "formula_or_rule": "1 when INCOME3 <= 4 (< 25,000 USD), else 0",
        "statistical_type": "nominal",
        "missing_value_policy": "Missing INCOME3 remains missing",
        "justification": "Uses the CDC household-income category below 25,000 USD",
        "limitations": "US-specific threshold; not directly generalizable to Morocco",
    },
    {
        "feature_name": "unemployment",
        "source_variables": "EMPLOY1",
        "formula_or_rule": "1 for codes 3 or 4 only",
        "statistical_type": "nominal",
        "missing_value_policy": "Missing EMPLOY1 remains missing",
        "justification": "Separates unemployed respondents from retirement, study and inability to work",
        "limitations": "Self-reported current status, not labor-market history",
    },
    {
        "feature_name": "financial_healthcare_barrier",
        "source_variables": "MEDCOST1",
        "formula_or_rule": "1 when code 1 Yes, else 0",
        "statistical_type": "nominal",
        "missing_value_policy": "Missing MEDCOST1 remains missing",
        "justification": "Direct indicator of cost-related access barrier",
        "limitations": "Does not measure all healthcare access barriers",
    },
    {
        "feature_name": "physical_health_category",
        "source_variables": "PHYSHLTH",
        "formula_or_rule": "zero_days, one_to_thirteen, fourteen_to_thirty",
        "statistical_type": "ordinal",
        "missing_value_policy": "Missing PHYSHLTH remains missing",
        "justification": "Parallel grouped representation of physical-health days",
        "limitations": "Redundant with PHYSHLTH and exploratory only",
    },
    {
        "feature_name": "frequent_physical_distress",
        "source_variables": "PHYSHLTH",
        "formula_or_rule": "1 when PHYSHLTH >= 14, else 0",
        "statistical_type": "nominal",
        "missing_value_policy": "Missing PHYSHLTH remains missing",
        "justification": "Thresholded physical-health indicator, separate from mental target",
        "limitations": "Potentially redundant with PHYSHLTH",
    },
    {
        "feature_name": "bmi_category",
        "source_variables": "_BMI5",
        "formula_or_rule": "<18.5, 18.5–<25, 25–<30, >=30",
        "statistical_type": "ordinal",
        "missing_value_policy": "Missing _BMI5 remains missing",
        "justification": "Conventional adult BMI grouping",
        "limitations": "BMI is an imperfect population indicator, not an individual diagnosis",
    },
    {
        "feature_name": "log1p__DRNKWK3",
        "source_variables": "_DRNKWK3",
        "formula_or_rule": "log1p(_DRNKWK3), drinks per week",
        "statistical_type": "numerical",
        "missing_value_policy": "Missing _DRNKWK3 remains missing",
        "justification": "Candidate reduction of strong right skew",
        "limitations": "Candidate transformation; valid extreme values are retained",
    },
    {
        "feature_name": "log1p__FRUTSU1",
        "source_variables": "_FRUTSU1",
        "formula_or_rule": "log1p(_FRUTSU1), servings per day after Phase 2 decoding",
        "statistical_type": "numerical",
        "missing_value_policy": "Missing _FRUTSU1 remains missing",
        "justification": "Candidate reduction of right skew",
        "limitations": "Units depend on CDC two-decimal decoding",
    },
    {
        "feature_name": "log1p__VEGESU1",
        "source_variables": "_VEGESU1",
        "formula_or_rule": "log1p(_VEGESU1), servings per day after Phase 2 decoding",
        "statistical_type": "numerical",
        "missing_value_policy": "Missing _VEGESU1 remains missing",
        "justification": "Candidate reduction of right skew",
        "limitations": "Units depend on CDC two-decimal decoding",
    },
    {
        "feature_name": "short_sleep_low_income",
        "source_variables": "SLEPTIM1, INCOME3",
        "formula_or_rule": "1 when sleep_category=short and low_income=1",
        "statistical_type": "nominal",
        "missing_value_policy": "Missing if either source is missing",
        "justification": "Small interpretable interaction for linear models",
        "limitations": "May be redundant for tree-based models",
    },
    {
        "feature_name": "physical_distress_inactivity",
        "source_variables": "PHYSHLTH, EXERANY2",
        "formula_or_rule": "1 when PHYSHLTH>=14 and EXERANY2=2 No",
        "statistical_type": "nominal",
        "missing_value_policy": "Missing if either source is missing",
        "justification": "Combines physical distress with verified inactivity code",
        "limitations": "Exploratory association, not a behavioral or clinical score",
    },
]


def _binary_from_condition(series: pd.Series, condition) -> pd.Series:
    result = pd.Series(pd.NA, index=series.index, dtype="Int64")
    known = series.notna()
    result.loc[known] = condition(series.loc[known]).astype("int64")
    return result


def _combine_binary(first: pd.Series, second: pd.Series) -> pd.Series:
    result = pd.Series(pd.NA, index=first.index, dtype="Int64")
    known = first.notna() & second.notna()
    result.loc[known] = (first.loc[known].eq(1) & second.loc[known].eq(1)).astype("int64")
    return result


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Append deterministic target-free features to the original predictors."""

    def fit(self, X: pd.DataFrame, y: Any = None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        required = {
            "SLEPTIM1", "INCOME3", "EMPLOY1", "MEDCOST1", "PHYSHLTH",
            "_BMI5", "_DRNKWK3", "_FRUTSU1", "_VEGESU1", "EXERANY2",
            *CHRONIC_FEATURES,
        }
        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Missing required source columns: {missing}")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.engineered_feature_names_ = np.asarray(ENGINEERED_FEATURES, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_in_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if list(X.columns) != list(self.feature_names_in_):
            raise ValueError("Input columns must match the fitted original-predictor columns")

        out = X.copy()
        sleep = X["SLEPTIM1"]
        income = X["INCOME3"]
        physical = X["PHYSHLTH"]

        sleep_category = pd.Series(pd.NA, index=X.index, dtype="object")
        sleep_known = sleep.notna()
        sleep_category.loc[sleep_known] = pd.cut(
            sleep.loc[sleep_known],
            bins=[0, 6, 9, 24],
            labels=["short", "reference", "long"],
            include_lowest=True,
        ).astype(object)
        out["sleep_category"] = sleep_category
        out["sleep_deviation"] = sleep.sub(8).abs()

        chronic_known = X[CHRONIC_FEATURES].notna().all(axis=1)
        chronic_count = X[CHRONIC_FEATURES].eq(1).sum(axis=1).astype("Int64")
        chronic_count.loc[~chronic_known] = pd.NA
        out["chronic_condition_count"] = chronic_count

        out["low_income"] = _binary_from_condition(income, lambda s: s <= 4)
        out["unemployment"] = _binary_from_condition(X["EMPLOY1"], lambda s: s.isin([3, 4]))
        out["financial_healthcare_barrier"] = _binary_from_condition(X["MEDCOST1"], lambda s: s.eq(1))

        physical_category = pd.Series(pd.NA, index=X.index, dtype="object")
        physical_known = physical.notna()
        physical_category.loc[physical_known] = pd.cut(
            physical.loc[physical_known],
            bins=[-1, 0, 13, 30],
            labels=["zero_days", "one_to_thirteen", "fourteen_to_thirty"],
        ).astype(object)
        out["physical_health_category"] = physical_category
        out["frequent_physical_distress"] = _binary_from_condition(physical, lambda s: s >= 14)

        bmi = X["_BMI5"]
        bmi_category = pd.Series(pd.NA, index=X.index, dtype="object")
        bmi_known = bmi.notna()
        bmi_category.loc[bmi_known] = pd.cut(
            bmi.loc[bmi_known],
            bins=[-np.inf, 18.5, 25, 30, np.inf],
            labels=["underweight", "normal_range", "overweight", "obesity_range"],
        ).astype(object)
        out["bmi_category"] = bmi_category

        for source in ["_DRNKWK3", "_FRUTSU1", "_VEGESU1"]:
            out[f"log1p_{source}"] = np.log1p(X[source])

        # Keep sleep missingness distinct from the valid value ``0``.
        short_sleep = pd.Series(pd.NA, index=X.index, dtype="Int64")
        known_sleep = sleep_category.notna()
        short_sleep.loc[known_sleep] = sleep_category.loc[known_sleep].eq("short").astype("int64")
        out["short_sleep_low_income"] = _combine_binary(short_sleep, out["low_income"])
        inactive = _binary_from_condition(X["EXERANY2"], lambda s: s.eq(2))
        out["physical_distress_inactivity"] = _combine_binary(
            out["frequent_physical_distress"], inactive
        )
        return out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        if input_features is None:
            input_features = self.feature_names_in_
        return np.concatenate([np.asarray(input_features, dtype=object), self.engineered_feature_names_])


def engineered_feature_metadata() -> list[dict[str, str]]:
    """Return a copy of the educational feature dictionary."""
    return [row.copy() for row in ENGINEERED_METADATA]
