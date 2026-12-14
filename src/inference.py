"""Inference service for the frozen SahaMind classification pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(__file__).resolve().parents[1]


class SahaMindInference:
    """Load the frozen artifact once and expose safe single-row inference."""

    def __init__(self, project_root: str | Path | None = None):
        self.project_root = Path(project_root) if project_root else DEFAULT_ROOT
        self.contract = json.loads(
            (self.project_root / "reports/inference_contract.json").read_text(encoding="utf-8")
        )
        self.model_metadata = json.loads(
            (self.project_root / "models/classification/model_metadata.json").read_text(encoding="utf-8")
        )
        self.pipeline = joblib.load(
            self.project_root / "models/classification/selected_binary_pipeline.joblib"
        )
        self.input_columns = list(self.contract["input_columns"])
        self.threshold = float(self.model_metadata["selected_threshold"])
        self._validate_loaded_pipeline()

    def _validate_loaded_pipeline(self) -> None:
        if not hasattr(self.pipeline, "predict_proba"):
            raise TypeError("The saved classification artifact must expose predict_proba")
        classifier = getattr(self.pipeline, "named_steps", {}).get("classifier")
        if classifier is None or not hasattr(classifier, "classes_"):
            raise TypeError("The saved pipeline does not expose a fitted classifier")
        self.classes_ = np.asarray(classifier.classes_)
        if 1 not in self.classes_:
            raise ValueError("The saved classifier has no positive class 1")
        self.positive_class_index = int(np.flatnonzero(self.classes_ == 1)[0])

    @staticmethod
    def _is_missing(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, str) and value == "":
            return True
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _parse_value(value: Any) -> Any:
        if SahaMindInference._is_missing(value):
            return np.nan
        if isinstance(value, str):
            text = value.strip()
            if text.lower() in {"missing", "non renseigné", "non renseigne", "na"}:
                return np.nan
            if text.lower().startswith("code_") or text.lower().startswith("code ") or text.lower().startswith("code cdc"):
                match = re.search(r"(\d+(?:\.\d+)?)\s*$", text)
                if match:
                    text = match.group(1)
            try:
                return float(text)
            except ValueError:
                return value
        return value

    def prepare_input(self, values: Mapping[str, Any]) -> pd.DataFrame:
        """Validate and convert UI values to the exact raw input schema."""
        missing = [name for name in self.input_columns if name not in values]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")
        extra = sorted(set(values) - set(self.input_columns))
        if extra:
            raise ValueError(f"Unexpected fields: {extra}")

        converted = {name: self._parse_value(values[name]) for name in self.input_columns}
        frame = pd.DataFrame([converted], columns=self.input_columns)
        for name in self.input_columns:
            frame[name] = frame[name].map(lambda value: np.nan if self._is_missing(value) else value)
        for name in {"_AGE80", "CHILDREN", "_DRNKWK3", "_BMI5", "_FRUTSU1", "_VEGESU1", "SLEPTIM1", "PHYSHLTH"}:
            frame[name] = pd.to_numeric(frame[name], errors="coerce")
        self._validate_ranges(frame)
        return frame

    def _validate_ranges(self, frame: pd.DataFrame) -> None:
        numeric_ranges = {
            "_AGE80": (1, 80), "CHILDREN": (0, 87), "_DRNKWK3": (0, 98999),
            "_BMI5": (1, 999.99), "_FRUTSU1": (0, 999.98), "_VEGESU1": (0, 999.98),
            "SLEPTIM1": (1, 24), "PHYSHLTH": (0, 30),
        }
        categorical_ranges = {
            "SEXVAR": (1, 2), "EDUCA": (1, 6), "MARITAL": (1, 6), "INCOME3": (1, 11),
            "EMPLOY1": (1, 8), "RENTHOM1": (1, 3), "MEDCOST1": (1, 2),
            "PRIMINS2": (1, 10), "PERSDOC3": (1, 3), "_SMOKER3": (1, 4),
            "EXERANY2": (1, 2), "GENHLTH": (1, 5), "CVDINFR4": (1, 2),
            "ASTHMA3": (1, 2), "DIABETE4": (1, 4), "BPHIGH6": (1, 4),
            "HAVARTH4": (1, 2), "DIFFWALK": (1, 2),
        }
        for name, (lower, upper) in {**numeric_ranges, **categorical_ranges}.items():
            value = frame.at[0, name]
            if pd.isna(value):
                continue
            try:
                numeric_value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be numeric or missing") from exc
            if not lower <= numeric_value <= upper:
                raise ValueError(f"{name} must be between {lower} and {upper}")

    def predict(self, values: Mapping[str, Any]) -> dict[str, Any]:
        frame = self.prepare_input(values)
        probabilities = self.pipeline.predict_proba(frame)[0]
        positive_probability = float(probabilities[self.positive_class_index])
        prediction = int(positive_probability >= self.threshold)
        return {
            "probability": positive_probability,
            "threshold": self.threshold,
            "prediction": prediction,
            "label": "Détresse mentale fréquente détectée" if prediction else "Aucune détresse fréquente détectée",
            "input_columns": list(frame.columns),
        }
