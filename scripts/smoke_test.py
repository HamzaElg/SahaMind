"""Fast local Phase 10 smoke test using synthetic profiles only."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference import SahaMindInference


service = SahaMindInference(ROOT)

profile = {
    "_AGE80": 22, "SEXVAR": 2, "EDUCA": 6, "MARITAL": 6, "CHILDREN": 0,
    "INCOME3": 8, "EMPLOY1": 1, "RENTHOM1": 1, "MEDCOST1": 2, "PRIMINS2": 1,
    "PERSDOC3": 1, "_SMOKER3": 4, "_DRNKWK3": 0, "EXERANY2": 1, "_BMI5": 22.5,
    "_FRUTSU1": 2, "_VEGESU1": 3, "SLEPTIM1": 8, "PHYSHLTH": 0, "GENHLTH": 1,
    "CVDINFR4": 2, "ASTHMA3": 2, "DIABETE4": 3, "BPHIGH6": 3, "HAVARTH4": 2, "DIFFWALK": 2,
}

result = service.predict(profile)
assert 0 <= result["probability"] <= 1
assert result["threshold"] == 0.10
print("Smoke test OK")
print({key: result[key] for key in ("probability", "threshold", "prediction")})
