"""Sensor self-health diagnostics: stuck, saturated, noisy, and cross-sensor checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SelfHealthConfig:
    """Thresholds for detecting faulty sensors before equipment inference."""

    full_scale_g: float = 8.0
    min_ptp_g: float = 0.002
    sat_ratio_thresh: float = 0.995
    max_sat_frac: float = 0.02
    max_diff_rms_g: float = 3.5
    min_temp_c: float = -40.0
    max_temp_c: float = 150.0
    active_current_amps: float = 1.0
    min_active_ptp_g: float = 0.01


@dataclass(frozen=True)
class SelfHealthResult:
    """Sensor self-health status and fault reason flags."""

    status: str  # "OK" or "SENSOR_FAULT"
    reasons: tuple[str, ...]
    ptp_g: float
    sat_frac: float
    diff_rms_g: float


def check_sensor_health(
    signal_g: np.ndarray,
    temp_c: float = 45.0,
    motor_current_amps: float | None = None,
    mic_rms: float | None = None,
    config: SelfHealthConfig | None = None,
) -> SelfHealthResult:
    """Detect stuck, saturated, excessively noisy, or cross-sensor-inconsistent sensors."""
    cfg = config or SelfHealthConfig()
    arr = np.asarray(signal_g, dtype=np.float64).ravel()
    if len(arr) < 2:
        return SelfHealthResult("SENSOR_FAULT", ("INSUFFICIENT_SAMPLES",), 0.0, 0.0, 0.0)

    ptp = float(np.max(arr) - np.min(arr))
    sat_frac = float(np.mean(np.abs(arr) >= cfg.sat_ratio_thresh * cfg.full_scale_g))
    diff_rms = float(np.sqrt(np.mean(np.diff(arr) ** 2)))

    reasons: list[str] = []
    if ptp < cfg.min_ptp_g:
        reasons.append("STUCK")
    if sat_frac > cfg.max_sat_frac:
        reasons.append("SATURATED")
    if diff_rms > cfg.max_diff_rms_g:
        reasons.append("EXCESS_NOISE")
    if temp_c < cfg.min_temp_c or temp_c > cfg.max_temp_c:
        reasons.append("TEMP_OUT_OF_RANGE")
    if motor_current_amps is not None and motor_current_amps >= cfg.active_current_amps and ptp < cfg.min_active_ptp_g:
        reasons.append("CROSS_SENSOR_CURRENT_MISMATCH")
    if mic_rms is not None and mic_rms >= 0.15 and ptp < cfg.min_active_ptp_g:
        reasons.append("CROSS_SENSOR_MIC_MISMATCH")

    status = "SENSOR_FAULT" if reasons else "OK"
    return SelfHealthResult(
        status=status,
        reasons=tuple(reasons),
        ptp_g=ptp,
        sat_frac=sat_frac,
        diff_rms_g=diff_rms,
    )
