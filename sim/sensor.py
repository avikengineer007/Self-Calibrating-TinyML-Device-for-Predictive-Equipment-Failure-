"""Injectable sensor drift models (bias walk, scale change, temperature coefficient) and noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DriftConfig:
    """Configuration for injectable accelerometer drift and measurement noise."""

    bias_walk_std: float = 0.0        # Random walk std in g / sqrt(s)
    bias_linear_rate: float = 0.0     # Linear bias drift in g / s
    scale_initial: float = 1.0        # Initial multiplicative sensitivity
    scale_drift_rate: float = 0.0     # Linear sensitivity drift in 1 / s
    scale_step_factor: float = 1.0    # Multiplicative step applied at scale_step_frac
    scale_step_frac: float = 0.5      # Normalized time [0, 1] where scale step occurs
    temp_coeff_offset: float = 0.0    # Offset drift in g / degC relative to temp_ref_c
    temp_coeff_scale: float = 0.0     # Sensitivity drift in (1 / degC) relative to temp_ref_c
    temp_ref_c: float = 25.0          # Calibration reference temperature in degC
    noise_std: float = 0.02           # Additive white Gaussian noise std in g

    def has_drift(self) -> bool:
        """Return True if any non-ideal drift mechanism is active."""
        return any(
            [
                self.bias_walk_std != 0.0,
                self.bias_linear_rate != 0.0,
                self.scale_initial != 1.0,
                self.scale_drift_rate != 0.0,
                self.scale_step_factor != 1.0,
                self.temp_coeff_offset != 0.0,
                self.temp_coeff_scale != 0.0,
            ]
        )


def generate_temperature_profile(
    t: np.ndarray,
    base_temp_c: float = 48.0,
    temp_rise_c: float = 10.0,
    ripple_amp_c: float = 0.4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a smooth thermal warm-up trajectory with minor ambient ripple."""
    if len(t) == 0:
        return np.zeros_like(t, dtype=np.float64)

    rng = rng or np.random.default_rng()
    t_rel = t - t[0]
    duration = max(float(t_rel[-1]), 1e-6)
    tau = max(0.35 * duration, 1e-3)
    warmup = base_temp_c + temp_rise_c * (1.0 - np.exp(-t_rel / tau))
    ripple = ripple_amp_c * np.sin(2.0 * np.pi * t_rel / max(duration, 1.0) + rng.uniform(0, 2 * np.pi))
    return (warmup + ripple).astype(np.float64)


def apply_sensor_model(
    clean_signal: np.ndarray,
    t: np.ndarray,
    temperature_c: np.ndarray,
    config: DriftConfig | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Apply scale change, bias walk, temperature-coefficient drift, and noise to a signal."""
    if len(clean_signal) != len(t) or len(temperature_c) != len(t):
        raise ValueError("clean_signal, t, and temperature_c must have identical lengths.")
    if len(t) == 0:
        empty = np.zeros_like(t, dtype=np.float64)
        return empty, {"gain": empty, "bias_walk": empty, "temp_offset": empty, "noise": empty}

    cfg = config or DriftConfig()
    rng = rng or np.random.default_rng()

    t_rel = t - t[0]
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.0
    delta_temp = temperature_c - cfg.temp_ref_c

    # 1. Multiplicative scale (initial + linear drift + optional step + temp sensitivity)
    gain = cfg.scale_initial + cfg.scale_drift_rate * t_rel
    if cfg.scale_step_factor != 1.0:
        step_idx = int(np.clip(round(cfg.scale_step_frac * len(t)), 0, len(t)))
        gain = gain.copy()
        gain[step_idx:] *= cfg.scale_step_factor
    gain = gain * (1.0 + cfg.temp_coeff_scale * delta_temp)

    # 2. Bias random walk + linear bias drift
    if cfg.bias_walk_std != 0.0 and dt > 0.0:
        steps = rng.normal(0.0, cfg.bias_walk_std * np.sqrt(dt), size=len(t))
        steps[0] = 0.0
        bias_walk = np.cumsum(steps) + cfg.bias_linear_rate * t_rel
    else:
        bias_walk = cfg.bias_linear_rate * t_rel

    # 3. Temperature-dependent offset
    temp_offset = cfg.temp_coeff_offset * delta_temp

    # 4. Additive white Gaussian noise
    noise = rng.normal(0.0, cfg.noise_std, size=len(t)) if cfg.noise_std > 0.0 else np.zeros_like(t)

    sensor_signal = gain * clean_signal + bias_walk + temp_offset + noise
    components = {
        "gain": gain.astype(np.float64),
        "bias_walk": bias_walk.astype(np.float64),
        "temp_offset": temp_offset.astype(np.float64),
        "noise": noise.astype(np.float64),
    }
    return sensor_signal.astype(np.float64), components
