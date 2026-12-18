"""TinyML feature extraction, self-calibration, and lightweight inference."""

from tinyml.calibration import (
    CalibrationConfig,
    CalibrationState,
    DriftEvaluationReport,
    IdleGravityCheckResult,
    evaluate_calibration_on_twin,
    fit_thermal_regression,
    idle_gravity_check,
    online_calibration_update,
)
from tinyml.features import (
    DEFAULT_BANDS_HZ,
    FeatureConfig,
    VibrationFeatures,
    extract_features,
    extract_features_batch,
)

__all__ = [
    "DEFAULT_BANDS_HZ",
    "FeatureConfig",
    "VibrationFeatures",
    "extract_features",
    "extract_features_batch",
    "CalibrationConfig",
    "CalibrationState",
    "DriftEvaluationReport",
    "IdleGravityCheckResult",
    "fit_thermal_regression",
    "idle_gravity_check",
    "online_calibration_update",
    "evaluate_calibration_on_twin",
]
