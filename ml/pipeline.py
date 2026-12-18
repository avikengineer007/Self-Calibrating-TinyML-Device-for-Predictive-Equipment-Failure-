"""End-to-end on-device inference pipeline: Self-Health -> Calibration -> Tiered Detector -> Arbiter."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ml.adaptation import AdaptiveHealthMonitor, detect_operating_mode
from ml.self_health import SelfHealthConfig, check_sensor_health
from tinyml.anomaly import INT8Autoencoder, Standardizer, StatisticalGate
from tinyml.arbiter import CalibrationArbiter
from tinyml.calibration import CalibrationConfig, CalibrationState, online_calibration_update
from tinyml.features import DEFAULT_BANDS_HZ, FeatureConfig, extract_features


@dataclass(frozen=True)
class PoisoningDefenceConfig:
    """Bounds to prevent slow-drift baseline-poisoning attacks."""

    max_cum_bias_drift_g: float = 0.25
    max_cum_scale_drift: float = 0.20
    min_temp_corr_for_large_drift: float = 0.55


@dataclass(frozen=True)
class PipelineDecision:
    """Auditable decision record emitted for each processed vibration window."""

    window_idx: int
    status: str  # "NORMAL", "DRIFT_CALIBRATED", "EQUIPMENT_FAULT", "SENSOR_FAULT"
    mode: str
    tier1_score: float
    tier2_woken: bool
    tier2_score: float | None
    health_index: float
    rul_windows: float | None
    calibration_frozen: bool
    calibration_updated: bool
    reasons: tuple[str, ...]
    dominant_band: str


@dataclass
class EdgePipeline:
    """Complete self-calibrating TinyML pipeline with tiered detection and poisoning defence."""

    scaler: Standardizer
    gate: StatisticalGate
    ae: INT8Autoencoder
    cal_state: CalibrationState
    arbiter: CalibrationArbiter
    health_monitor: AdaptiveHealthMonitor
    fs: float = 10000.0
    cal_cfg: CalibrationConfig = field(default_factory=CalibrationConfig)
    sh_cfg: SelfHealthConfig = field(default_factory=SelfHealthConfig)
    feat_cfg: FeatureConfig = field(default_factory=FeatureConfig)
    poison_cfg: PoisoningDefenceConfig = field(default_factory=PoisoningDefenceConfig)

    def __post_init__(self) -> None:
        self._init_bias_0 = self.cal_state.bias_0_g
        self._init_scale_0 = self.cal_state.scale_0
        self._window_idx = 0
        self.decision_log: list[PipelineDecision] = []

    def process_window(
        self,
        axes_signals: np.ndarray,
        temp_c: float,
        motor_current_amps: float | None = None,
        mic_rms: float | None = None,
    ) -> PipelineDecision:
        """Process a 3-axis `(3, N)` or 1-axis `(N,)` vibration window."""
        arr = np.asarray(axes_signals, dtype=np.float64)
        primary = arr[0] if arr.ndim == 2 else arr
        idx = self._window_idx
        self._window_idx += 1

        # 1. Sensor self-health check (always first; SENSOR_FAULT never treated as healthy)
        sh = check_sensor_health(
            primary,
            temp_c=temp_c,
            motor_current_amps=motor_current_amps,
            mic_rms=mic_rms,
            config=self.sh_cfg,
        )
        if sh.status == "SENSOR_FAULT":
            dec = PipelineDecision(
                window_idx=idx,
                status="SENSOR_FAULT",
                mode="unknown",
                tier1_score=0.0,
                tier2_woken=False,
                tier2_score=None,
                health_index=0.0,
                rul_windows=None,
                calibration_frozen=True,
                calibration_updated=False,
                reasons=sh.reasons,
                dominant_band="none",
            )
            self.decision_log.append(dec)
            return dec

        # 2. Apply current thermal/online calibration
        cal_primary = self.cal_state.apply(primary, temp_c)
        mode = detect_operating_mode(cal_primary, fs=self.fs)

        # 3. Extract features on calibrated signal
        feats = extract_features(cal_primary, config=self.feat_cfg)
        x_std = self.scaler.transform(feats.to_vector().reshape(1, -1))

        # 4. Tiered detector: Tier 1 always on; Tier 2 INT8 AE woken only when Tier 1 triggers
        tier1_score = float(self.gate.score_samples(x_std)[0])
        tier2_woken = tier1_score > self.gate.threshold_
        tier2_score: float | None = None
        if tier2_woken:
            tier2_score = float(self.ae.score_samples(x_std)[0])

        # 5. Per-mode adaptive health & RUL
        combined_score = tier2_score if tier2_score is not None else tier1_score
        adapt = self.health_monitor.update(mode, combined_score)

        # 6. Drift-vs-Fault Arbiter
        ev = self.arbiter.step(arr, mean_temp_c=temp_c, features=feats)

        # 7. Baseline-poisoning (slow-drift attack) defence
        cum_bias_delta = abs(self.cal_state.bias_0_g - self._init_bias_0)
        cum_scale_delta = abs(self.cal_state.scale_0 - self._init_scale_0)
        poisoning_suspected = (
            (
                cum_bias_delta > self.poison_cfg.max_cum_bias_drift_g
                or abs(ev.dc_shift_g) > self.poison_cfg.max_cum_bias_drift_g
                or cum_scale_delta > self.poison_cfg.max_cum_scale_drift
            )
            and ev.temp_correlation < self.poison_cfg.min_temp_corr_for_large_drift
        )

        frozen = ev.calibration_frozen or poisoning_suspected
        cal_updated = False
        reasons: list[str] = []

        if poisoning_suspected:
            reasons.append("BASELINE_POISONING_DEFENCE_FREEZE")
        if ev.decision == "fault":
            reasons.append(
                f"FAULT_DETECTED(loc={ev.spectral_localisation:.2f},kurt={ev.kurtosis:.2f},uni={ev.cross_axis_uniformity:.2f})"
            )
            status = "EQUIPMENT_FAULT"
        elif ev.decision == "drift" and not frozen:
            self.cal_state, _ = online_calibration_update(
                self.cal_state, primary, temp_c, config=self.cal_cfg
            )
            cal_updated = self.cal_state.updates_applied > 0
            reasons.append(
                f"DRIFT_COMPENSATED(t_corr={ev.temp_correlation:.2f},uni={ev.cross_axis_uniformity:.2f},dc={ev.dc_shift_g:.3f}g)"
            )
            status = "DRIFT_CALIBRATED"
        elif adapt.is_anomalous and frozen:
            reasons.append("ANOMALOUS_UNDER_FREEZE")
            status = "EQUIPMENT_FAULT"
        else:
            reasons.append("WITHIN_NORMAL_BASELINE")
            status = "NORMAL"

        band_idx = int(np.argmax(feats.band_energies))
        lo_hz, hi_hz = DEFAULT_BANDS_HZ[band_idx]
        dominant_band = f"{int(lo_hz)}-{int(hi_hz)}Hz"

        dec = PipelineDecision(
            window_idx=idx,
            status=status,
            mode=mode,
            tier1_score=tier1_score,
            tier2_woken=tier2_woken,
            tier2_score=tier2_score,
            health_index=adapt.health_index,
            rul_windows=adapt.rul_windows,
            calibration_frozen=frozen,
            calibration_updated=cal_updated,
            reasons=tuple(reasons),
            dominant_band=dominant_band,
        )
        self.decision_log.append(dec)
        return dec
