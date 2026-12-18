"""Self-calibration module: thermal regression, idle-state gravity check, and bounded online updates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.machine import OPERATING_MODES, get_operating_mode
from sim.sensor import DriftConfig
from sim.twin import DigitalTwin


@dataclass(frozen=True)
class CalibrationConfig:
    """Configuration for thermal compensation, idle gravity check, and bounded online updates."""

    temp_ref_c: float = 25.0
    gravity_ref_g: float = 0.0
    idle_max_ac_rms_g: float = 0.25
    gravity_tol_g: float = 0.05
    lr_bias: float = 0.35
    lr_scale: float = 0.25
    max_bias_step_g: float = 0.05
    max_scale_step: float = 0.03
    min_scale: float = 0.50
    max_scale: float = 2.00
    max_abs_bias_g: float = 2.00


@dataclass
class CalibrationState:
    """Learned thermal + online calibration parameters."""

    bias_0_g: float = 0.0
    bias_temp_coeff: float = 0.0
    scale_0: float = 1.0
    scale_temp_coeff: float = 0.0
    temp_ref_c: float = 25.0
    updates_applied: int = 0

    def predict_bias(self, temp_c: np.ndarray | float) -> np.ndarray | float:
        return self.bias_0_g + self.bias_temp_coeff * (temp_c - self.temp_ref_c)

    def predict_scale(self, temp_c: np.ndarray | float) -> np.ndarray | float:
        scale = self.scale_0 + self.scale_temp_coeff * (temp_c - self.temp_ref_c)
        return np.clip(scale, 0.25, 4.0)

    def apply(self, signal_g: np.ndarray, temp_c: np.ndarray | float) -> np.ndarray:
        """Compensate sensor signal for estimated bias and scale at temperature `temp_c`."""
        b = self.predict_bias(temp_c)
        s = self.predict_scale(temp_c)
        return (np.asarray(signal_g, dtype=np.float64) - b) / s


def _fit_linear_1d(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Closed-form OLS fit y = intercept + slope * x."""
    if len(x) < 2 or np.allclose(x, x[0]):
        return float(np.mean(y)), 0.0
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    denom = float(np.sum(dx * dx))
    if denom <= 1e-12:
        return y_mean, 0.0
    slope = float(np.sum(dx * (y - y_mean)) / denom)
    intercept = y_mean - slope * x_mean
    return intercept, slope


def fit_thermal_regression(
    temps_c: np.ndarray,
    observed_biases_g: np.ndarray,
    observed_scales: np.ndarray | None = None,
    config: CalibrationConfig | None = None,
) -> CalibrationState:
    """Fit linear thermal regression for bias(T) and scale(T) relative to `temp_ref_c`."""
    cfg = config or CalibrationConfig()
    t_arr = np.asarray(temps_c, dtype=np.float64).ravel()
    b_arr = np.asarray(observed_biases_g, dtype=np.float64).ravel()
    if len(t_arr) == 0 or len(t_arr) != len(b_arr):
        raise ValueError("temps_c and observed_biases_g must be non-empty and equal length.")

    dt = t_arr - cfg.temp_ref_c
    b0, alpha_b = _fit_linear_1d(dt, b_arr)

    if observed_scales is not None:
        s_arr = np.asarray(observed_scales, dtype=np.float64).ravel()
        if len(s_arr) != len(t_arr):
            raise ValueError("observed_scales must match temps_c length.")
        s0, alpha_s = _fit_linear_1d(dt, s_arr)
        s0 = float(np.clip(s0, cfg.min_scale, cfg.max_scale))
    else:
        s0, alpha_s = 1.0, 0.0

    return CalibrationState(
        bias_0_g=float(np.clip(b0, -cfg.max_abs_bias_g, cfg.max_abs_bias_g)),
        bias_temp_coeff=float(alpha_b),
        scale_0=s0,
        scale_temp_coeff=float(alpha_s),
        temp_ref_c=cfg.temp_ref_c,
        updates_applied=0,
    )


@dataclass(frozen=True)
class IdleGravityCheckResult:
    """Result of an idle-state static gravity check."""

    is_idle: bool
    ac_rms_g: float
    dc_mean_g: float
    dc_error_g: float
    gravity_ok: bool


def idle_gravity_check(
    signal_g: np.ndarray,
    temp_c: np.ndarray | float,
    state: CalibrationState,
    config: CalibrationConfig | None = None,
) -> IdleGravityCheckResult:
    """Verify static gravity offset on calibrated signal when machine is in idle/low-AC state."""
    cfg = config or CalibrationConfig()
    calibrated = state.apply(signal_g, temp_c)
    dc_mean = float(np.mean(calibrated))
    ac_rms = float(np.sqrt(np.mean((calibrated - dc_mean) ** 2)))
    is_idle = ac_rms <= cfg.idle_max_ac_rms_g
    dc_error = dc_mean - cfg.gravity_ref_g
    gravity_ok = is_idle and (abs(dc_error) <= cfg.gravity_tol_g)
    return IdleGravityCheckResult(
        is_idle=is_idle,
        ac_rms_g=ac_rms,
        dc_mean_g=dc_mean,
        dc_error_g=dc_error,
        gravity_ok=gravity_ok,
    )


def online_calibration_update(
    state: CalibrationState,
    signal_g: np.ndarray,
    temp_c: np.ndarray | float,
    ref_ac_rms_g: float | None = None,
    config: CalibrationConfig | None = None,
) -> tuple[CalibrationState, IdleGravityCheckResult]:
    """Perform a bounded online update of bias_0 and (optionally) scale_0.

    - Bias update is gated by the idle-state AC-RMS check (or DC mean vs gravity_ref_g)
      with step size bounded by `max_bias_step_g`.
    - Scale update (when `ref_ac_rms_g` is provided for a known healthy mode) compares
      calibrated AC RMS against `ref_ac_rms_g` with step bounded by `max_scale_step`.
    """
    cfg = config or CalibrationConfig()
    grav = idle_gravity_check(signal_g, temp_c, state, config=cfg)

    new_b0 = state.bias_0_g
    new_s0 = state.scale_0
    updated = False

    # 1. Bounded bias update using DC error (mean_raw - gravity_ref*s - b(T))
    # Since grav.dc_error_g is in calibrated units, multiply by current scale to map to b_0
    mean_temp = float(np.mean(temp_c))
    cur_scale = float(state.predict_scale(mean_temp))
    if grav.is_idle:
        raw_step_b = cfg.lr_bias * grav.dc_error_g * cur_scale
        step_b = float(np.clip(raw_step_b, -cfg.max_bias_step_g, cfg.max_bias_step_g))
        new_b0 = float(np.clip(new_b0 + step_b, -cfg.max_abs_bias_g, cfg.max_abs_bias_g))
        updated = True

    # 2. Bounded scale update when reference healthy AC RMS is known
    if ref_ac_rms_g is not None and ref_ac_rms_g > 1e-6:
        calibrated = state.apply(signal_g, temp_c)
        cal_ac_rms = float(np.sqrt(np.mean((calibrated - np.mean(calibrated)) ** 2)))
        ratio = cal_ac_rms / ref_ac_rms_g
        # If calibrated AC RMS is `ratio` * ref, true sensor scale is `cur_scale * ratio`
        raw_step_s = cfg.lr_scale * (ratio - 1.0) * cur_scale
        step_s = float(np.clip(raw_step_s, -cfg.max_scale_step, cfg.max_scale_step))
        new_s0 = float(np.clip(new_s0 + step_s, cfg.min_scale, cfg.max_scale))
        updated = True

    next_state = CalibrationState(
        bias_0_g=new_b0,
        bias_temp_coeff=state.bias_temp_coeff,
        scale_0=new_s0,
        scale_temp_coeff=state.scale_temp_coeff,
        temp_ref_c=state.temp_ref_c,
        updates_applied=state.updates_applied + (1 if updated else 0),
    )
    return next_state, grav


@dataclass(frozen=True)
class DriftEvaluationReport:
    """Before/after residual error metrics on a drifted digital twin run."""

    profile_name: str
    waveform_rmse_before_g: float
    waveform_rmse_after_g: float
    bias_mae_before_g: float
    bias_mae_after_g: float
    rms_rel_err_before_pct: float
    rms_rel_err_after_pct: float


def evaluate_calibration_on_twin(
    drift_config: DriftConfig,
    profile_name: str = "custom",
    fs: float = 10000.0,
    duration_s: float = 4.0,
    window_sec: float = 0.5,
    seed: int = 42,
) -> DriftEvaluationReport:
    """Evaluate thermal regression + online bounded updates on a drifted DigitalTwin run."""
    twin = DigitalTwin(fs=fs)
    cfg = CalibrationConfig(temp_ref_c=25.0, idle_max_ac_rms_g=0.25)

    # 1. Healthy warm-up calibration sweep across operating modes (captures temp range 32..80 C)
    cal_temps: list[float] = []
    cal_biases: list[float] = []
    cal_scales: list[float] = []
    ref_ac_rms_by_mode: dict[str, float] = {}

    for idx, mode in enumerate(OPERATING_MODES):
        clean_ref = twin.simulate(duration_s=1.0, mode=mode, fault_type="healthy", seed=seed + 100 + idx)
        ref_ac_rms = float(np.sqrt(np.mean((clean_ref.clean_signal - np.mean(clean_ref.clean_signal)) ** 2)))
        ref_ac_rms_by_mode[mode] = ref_ac_rms

        drifted_cal = twin.simulate(
            duration_s=1.5,
            mode=mode,
            fault_type="healthy",
            drift_config=drift_config,
            seed=seed + 200 + idx,
        )
        win_len = int(round(window_sec * fs))
        for start in range(0, len(drifted_cal.t) - win_len + 1, win_len):
            seg_s = drifted_cal.sensor_signal[start : start + win_len]
            seg_t = drifted_cal.temperature_c[start : start + win_len]
            seg_ac_rms = float(np.sqrt(np.mean((seg_s - np.mean(seg_s)) ** 2)))
            cal_temps.append(float(np.mean(seg_t)))
            cal_biases.append(float(np.mean(seg_s)))
            cal_scales.append(seg_ac_rms / max(ref_ac_rms, 1e-6))

    state = fit_thermal_regression(
        np.array(cal_temps),
        np.array(cal_biases),
        np.array(cal_scales),
        config=cfg,
    )

    # 2. Streaming evaluation on an idle -> nominal drifted sequence
    win_len = int(round(window_sec * fs))
    clean_chunks: list[np.ndarray] = []
    raw_chunks: list[np.ndarray] = []
    cal_chunks: list[np.ndarray] = []

    for step_idx, mode in enumerate(("idle", "idle", "nominal", "nominal", "idle", "nominal")):
        sim_res = twin.simulate(
            duration_s=duration_s / 6.0 if duration_s >= 3.0 else 0.5,
            mode=mode,
            fault_type="healthy",
            drift_config=drift_config,
            seed=seed + 500 + step_idx,
        )
        n_use = min(len(sim_res.t), win_len)
        seg_clean = sim_res.clean_signal[:n_use]
        seg_raw = sim_res.sensor_signal[:n_use]
        seg_temp = sim_res.temperature_c[:n_use]

        state, _ = online_calibration_update(
            state,
            seg_raw,
            seg_temp,
            ref_ac_rms_g=ref_ac_rms_by_mode[mode],
            config=cfg,
        )
        seg_cal = state.apply(seg_raw, seg_temp)

        clean_chunks.append(seg_clean)
        raw_chunks.append(seg_raw)
        cal_chunks.append(seg_cal)

    clean_all = np.concatenate(clean_chunks)
    raw_all = np.concatenate(raw_chunks)
    cal_all = np.concatenate(cal_chunks)

    rmse_before = float(np.sqrt(np.mean((raw_all - clean_all) ** 2)))
    rmse_after = float(np.sqrt(np.mean((cal_all - clean_all) ** 2)))

    bias_before = float(np.mean(np.abs([np.mean(r - c) for r, c in zip(raw_chunks, clean_chunks)])))
    bias_after = float(np.mean(np.abs([np.mean(k - c) for k, c in zip(cal_chunks, clean_chunks)])))

    rms_errs_before = [
        abs(np.sqrt(np.mean(r**2)) - np.sqrt(np.mean(c**2))) / max(np.sqrt(np.mean(c**2)), 1e-6) * 100.0
        for r, c in zip(raw_chunks, clean_chunks)
    ]
    rms_errs_after = [
        abs(np.sqrt(np.mean(k**2)) - np.sqrt(np.mean(c**2))) / max(np.sqrt(np.mean(c**2)), 1e-6) * 100.0
        for k, c in zip(cal_chunks, clean_chunks)
    ]

    return DriftEvaluationReport(
        profile_name=profile_name,
        waveform_rmse_before_g=rmse_before,
        waveform_rmse_after_g=rmse_after,
        bias_mae_before_g=bias_before,
        bias_mae_after_g=bias_after,
        rms_rel_err_before_pct=float(np.mean(rms_errs_before)),
        rms_rel_err_after_pct=float(np.mean(rms_errs_after)),
    )


def main() -> None:
    from sim.dataset import DRIFT_PROFILES

    print("Calibration Evaluation on Digital Twin (Before -> After):")
    for name in ("bias_walk", "scale_change", "temp_coeff", "combined"):
        rep = evaluate_calibration_on_twin(DRIFT_PROFILES[name], profile_name=name)
        print(
            f"  [{rep.profile_name:12s}] "
            f"RMSE: {rep.waveform_rmse_before_g:.4f}g -> {rep.waveform_rmse_after_g:.4f}g | "
            f"Bias MAE: {rep.bias_mae_before_g:.4f}g -> {rep.bias_mae_after_g:.4f}g | "
            f"RMS Err: {rep.rms_rel_err_before_pct:.1f}% -> {rep.rms_rel_err_after_pct:.1f}%"
        )


if __name__ == "__main__":
    main()
