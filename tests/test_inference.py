import unittest
from pathlib import Path

import numpy as np

from src.inference import SahaMindInference


ROOT = Path(__file__).resolve().parents[1]


def valid_profile():
    return {
        "_AGE80": 22, "SEXVAR": 2, "EDUCA": 6, "MARITAL": 6, "CHILDREN": 0,
        "INCOME3": 8, "EMPLOY1": 1, "RENTHOM1": 1, "MEDCOST1": 2, "PRIMINS2": 1,
        "PERSDOC3": 1, "_SMOKER3": 4, "_DRNKWK3": 0, "EXERANY2": 1, "_BMI5": 22.5,
        "_FRUTSU1": 2, "_VEGESU1": 3, "SLEPTIM1": 8, "PHYSHLTH": 0, "GENHLTH": 1,
        "CVDINFR4": 2, "ASTHMA3": 2, "DIABETE4": 3, "BPHIGH6": 3, "HAVARTH4": 2, "DIFFWALK": 2,
    }


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = SahaMindInference(ROOT)

    def test_artifact_and_contract(self):
        self.assertEqual(len(self.service.input_columns), 26)
        self.assertEqual(self.service.threshold, 0.10)
        self.assertEqual(self.service.positive_class_index, 1)

    def test_valid_prediction_is_structured_and_deterministic(self):
        values = valid_profile()
        first = self.service.predict(values)
        second = self.service.predict(values)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["probability"], 0.0)
        self.assertLessEqual(first["probability"], 1.0)
        self.assertIn(first["prediction"], (0, 1))

    def test_missing_optional_values(self):
        values = valid_profile()
        values["INCOME3"] = None
        values["_BMI5"] = None
        result = self.service.predict(values)
        self.assertIn(result["prediction"], (0, 1))

    def test_human_readable_code_is_accepted(self):
        values = valid_profile()
        values["SEXVAR"] = "code_2"
        values["GENHLTH"] = "Code CDC 1"
        result = self.service.predict(values)
        self.assertIn(result["prediction"], (0, 1))

    def test_invalid_category_is_rejected(self):
        values = valid_profile()
        values["SEXVAR"] = 7
        with self.assertRaises(ValueError):
            self.service.predict(values)

    def test_out_of_range_numeric_is_rejected(self):
        values = valid_profile()
        values["SLEPTIM1"] = 30
        with self.assertRaises(ValueError):
            self.service.predict(values)

    def test_missing_required_field_is_rejected(self):
        values = valid_profile()
        values.pop("_AGE80")
        with self.assertRaises(ValueError):
            self.service.predict(values)

    def test_schema_is_exact(self):
        frame = self.service.prepare_input(valid_profile())
        self.assertEqual(list(frame.columns), self.service.input_columns)
        self.assertEqual(frame.shape, (1, 26))


if __name__ == "__main__":
    unittest.main()
