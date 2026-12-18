"""Self-calibrating vs. fault-detection Arbiter with calibration freeze."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from tinyml.features import FeatureConfig, VibrationFeatures, extract_features

ArbiterDecision = Literal["normal", "drift", "fault"]
ARBITER_CLASSES: tuple[ArbiterDecision, ...] = ("normal", "drift", "fault")


@dataclass(frozen=True)
class ArbiterConfig:
    """Thresholds and weights for the drift-vs-fault arbiter."""

    history_len: int = 10
    drift_dc_thresh_g: float = 0.04
    drift_rms_shift_thresh: float = 0.08
    fault_kurtosis_thresh: float = 3.8
    fault_res_ratio_thresh: float = 0.12
    fault_env_peak_thresh: float = 0.045
    temp_corr_thresh: float = 0.60
    cross_axis_uniformity_thresh: float = 0.65
    rapid_change_thresh: float = 0.35
    freeze_latch_windows: int = 5


@dataclass(frozen=True)
class ArbiterEvidence:
    """Diagnostic signals computed by the arbiter for a single window."""

    temp_correlation: float
    cross_axis_uniformity: float
    spectral_localisation: float
    change_rate: float
    dc_shift_g: float
    rms_rel_shift: float
    kurtosis: float
    decision: ArbiterDecision
    calibration_frozen: bool


class CalibrationArbiter:
    """Arbitrates between normal operation, sensor drift, and mechanical faults.

    Uses four physical discriminators:
      1. Temperature correlation: |corr(dc_shift, temperature)| over recent history.
      2. Cross-axis uniformity: min/max ratio of per-axis relative shifts (high for drift,
         low for directional radial bearing faults).
      3. Spectral localisation: concentration of energy in the bearing resonance band
         (1000-3500 Hz) + envelope peak strength + kurtosis.
      4. Change rate: rate of change of high-frequency spectral/kurtosis features.

    Latches `calibration_frozen = True` whenever a fault is detected to prevent
    online calibration from adapting away real equipment degradation.
    """

    def __init__(
        self,
        baseline_rms_g: float,
        baseline_dc_g: float = 0.0,
        baseline_res_ratio: float = 0.05,
        config: ArbiterConfig | None = None,
        feature_config: FeatureConfig | None = None,
    ) -> None:
        self.baseline_rms_g = max(float(baseline_rms_g), 1e-6)
        self.baseline_dc_g = float(baseline_dc_g)
        self.baseline_res_ratio = float(baseline_res_ratio)
        self.cfg = config or ArbiterConfig()
        self.feat_cfg = feature_config or FeatureConfig()

        self._temp_hist: deque[float] = deque(maxlen=self.cfg.history_len)
        self._dc_hist: deque[float] = deque(maxlen=self.cfg.history_len)
        self._hf_hist: deque[float] = deque(maxlen=self.cfg.history_len)
        self._freeze_counter: int = 0
        self.calibration_frozen: bool = False

    def reset(self) -> None:
        self._temp_hist.clear()
        self._dc_hist.clear()
        self._hf_hist.clear()
        self._freeze_counter = 0
        self.calibration_frozen = False

    def unfreeze(self) -> None:
        """Manually clear calibration freeze latch after maintenance/inspection."""
        self._freeze_counter = 0
        self.calibration_frozen = False

    def _compute_temp_correlation(self) -> float:
        if len(self._temp_hist) < 3:
            return 0.0
        t_arr = np.array(self._temp_hist, dtype=np.float64)
        d_arr = np.array(self._dc_hist, dtype=np.float64)
        if np.std(t_arr) < 1e-4 or np.std(d_arr) < 1e-4:
            return 0.0
        corr = float(np.corrcoef(t_arr, d_arr)[0, 1])
        return abs(corr) if np.isfinite(corr) else 0.0

    def _compute_cross_axis_uniformity(self, axes_signals: np.ndarray) -> float:
        """Compute uniformity across 3 axes (shape `(3, N)`): 1.0 = uniform, 0.0 = single-axis."""
        if axes_signals.ndim != 2 or axes_signals.shape[0] < 2:
            return 1.0
        dc_shifts = np.abs(np.mean(axes_signals, axis=1) - self.baseline_dc_g)
        ac_rms = np.sqrt(np.mean((axes_signals - np.mean(axes_signals, axis=1, keepdims=True)) ** 2, axis=1))
        rel_ac_shift = np.abs(ac_rms - self.baseline_rms_g) / self.baseline_rms_g

        # Combine DC and AC relative shifts per axis
        axis_shift = dc_shifts + 0.5 * rel_ac_shift
        max_s = float(np.max(axis_shift))
        if max_s < 1e-4:
            return 1.0
        min_s = float(np.min(axis_shift))
        return float(np.clip(min_s / max_s, 0.0, 1.0))

    def step(
        self,
        axes_signals: np.ndarray,
        mean_temp_c: float,
        features: VibrationFeatures | None = None,
    ) -> ArbiterEvidence:
        """Evaluate one window (shape `(N,)` or `(3, N)`) and update calibration freeze state."""
        arr = np.asarray(axes_signals, dtype=np.float64)
        primary = arr[0] if arr.ndim == 2 else arr
        feats = features or extract_features(primary, config=self.feat_cfg)

        dc_shift = float(np.mean(primary) - self.baseline_dc_g)
        ac_rms = float(np.sqrt(np.mean((primary - np.mean(primary)) ** 2)))
        rms_rel_shift = abs(ac_rms - self.baseline_rms_g) / self.baseline_rms_g

        total_band = max(sum(feats.band_energies), 1e-9)
        res_energy = feats.band_energies[2] if len(feats.band_energies) > 2 else 0.0
        res_ratio = float(res_energy / total_band)
        env_peak_1 = float(feats.env_peak_mags[0]) if feats.env_peak_mags else 0.0

        self._temp_hist.append(float(mean_temp_c))
        self._dc_hist.append(dc_shift)
        self._hf_hist.append(res_ratio)

        temp_corr = self._compute_temp_correlation()
        cross_axis_uni = self._compute_cross_axis_uniformity(arr)
        spectral_loc = float(
            np.clip(
                0.5 * (res_ratio / max(self.cfg.fault_res_ratio_thresh, 1e-6))
                + 0.3 * (env_peak_1 / max(self.cfg.fault_env_peak_thresh, 1e-6))
                + 0.2 * (max(feats.kurtosis - 3.0, 0.0) / max(self.cfg.fault_kurtosis_thresh - 3.0, 1e-3)),
                0.0,
                3.0,
            )
        )

        if len(self._hf_hist) >= 2:
            change_rate = abs(self._hf_hist[-1] - self._hf_hist[-2]) / max(self.baseline_res_ratio, 0.05)
        else:
            change_rate = 0.0

        # Fault indicators: localized resonance/kurtosis OR rapid HF jump OR anisotropic HF
        has_hf_resonance = res_ratio >= max(self.baseline_res_ratio * 1.6, 0.06)
        fault_score = 0.0
        if res_ratio >= self.cfg.fault_res_ratio_thresh:
            fault_score += 1.0
        if has_hf_resonance and env_peak_1 >= self.cfg.fault_env_peak_thresh:
            fault_score += 0.8
        if feats.kurtosis >= self.cfg.fault_kurtosis_thresh:
            fault_score += 0.8
        if change_rate >= self.cfg.rapid_change_thresh and has_hf_resonance:
            fault_score += 0.6
        if cross_axis_uni < self.cfg.cross_axis_uniformity_thresh and has_hf_resonance:
            fault_score += 0.7

        # Drift indicators: DC/scale shift without localized bearing resonance
        has_macro_shift = (
            abs(dc_shift) >= self.cfg.drift_dc_thresh_g
            or rms_rel_shift >= self.cfg.drift_rms_shift_thresh
        )
        drift_score = 0.0
        if has_macro_shift and not has_hf_resonance:
            drift_score += 0.8
        if temp_corr >= self.cfg.temp_corr_thresh and has_macro_shift:
            drift_score += 0.7
        if cross_axis_uni >= self.cfg.cross_axis_uniformity_thresh and has_macro_shift:
            drift_score += 0.5

        if fault_score >= 1.4:
            decision: ArbiterDecision = "fault"
            self._freeze_counter = self.cfg.freeze_latch_windows
            self.calibration_frozen = True
        elif drift_score >= 0.8:
            decision = "drift"
            if self._freeze_counter > 0:
                self._freeze_counter -= 1
                if self._freeze_counter == 0:
                    self.calibration_frozen = False
        else:
            decision = "normal"
            if self._freeze_counter > 0:
                self._freeze_counter -= 1
                if self._freeze_counter == 0:
                    self.calibration_frozen = False

        return ArbiterEvidence(
            temp_correlation=temp_corr,
            cross_axis_uniformity=cross_axis_uni,
            spectral_localisation=spectral_loc,
            change_rate=change_rate,
            dc_shift_g=dc_shift,
            rms_rel_shift=rms_rel_shift,
            kurtosis=feats.kurtosis,
            decision=decision,
            calibration_frozen=self.calibration_frozen,
        )
