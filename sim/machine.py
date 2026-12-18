"""Rotating machine physics and operating mode definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

OperatingModeName = Literal["idle", "nominal", "heavy_load"]
OPERATING_MODES: tuple[OperatingModeName, ...] = ("idle", "nominal", "heavy_load")


@dataclass(frozen=True)
class OperatingModeSpec:
    """Physical parameters characterizing a machine operating mode."""

    name: OperatingModeName
    rpm: float
    load_factor: float
    base_amp_g: float
    ambient_temp_c: float
    temp_rise_c: float

    @property
    def shaft_hz(self) -> float:
        return self.rpm / 60.0


_MODE_SPECS: dict[OperatingModeName, OperatingModeSpec] = {
    "idle": OperatingModeSpec(
        name="idle",
        rpm=900.0,
        load_factor=0.35,
        base_amp_g=0.18,
        ambient_temp_c=32.0,
        temp_rise_c=4.0,
    ),
    "nominal": OperatingModeSpec(
        name="nominal",
        rpm=1800.0,
        load_factor=1.0,
        base_amp_g=0.45,
        ambient_temp_c=48.0,
        temp_rise_c=10.0,
    ),
    "heavy_load": OperatingModeSpec(
        name="heavy_load",
        rpm=2700.0,
        load_factor=1.65,
        base_amp_g=0.80,
        ambient_temp_c=65.0,
        temp_rise_c=18.0,
    ),
}


def get_operating_mode(mode: OperatingModeName) -> OperatingModeSpec:
    """Return the OperatingModeSpec for a named operating mode."""
    if mode not in _MODE_SPECS:
        raise ValueError(f"Unknown operating mode {mode!r}. Expected one of {OPERATING_MODES}.")
    return _MODE_SPECS[mode]


def synthesize_machine_vibration(
    t: np.ndarray,
    mode: OperatingModeName = "nominal",
    speed_jitter_std: float = 0.002,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize healthy rotating-machine baseline vibration (shaft harmonics + background).

    Includes 1X unbalance, 2X misalignment, 3X/4X structural harmonics, and low-level
    broadband mechanical background scaled by the operating mode's load factor.
    """
    if len(t) == 0:
        return np.zeros_like(t, dtype=np.float64)

    rng = rng or np.random.default_rng()
    spec = get_operating_mode(mode)
    f_r = spec.shaft_hz

    # Slight instantaneous speed wander integrated into phase
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    freq_inst = f_r * (1.0 + rng.normal(0.0, speed_jitter_std, size=len(t)))
    phase_1x = 2.0 * np.pi * np.cumsum(freq_inst) * dt
    phi0 = rng.uniform(0.0, 2.0 * np.pi, size=4)

    amp = spec.base_amp_g
    # 1X unbalance + 2X misalignment + 3X/4X harmonics
    vib = (
        1.00 * amp * np.sin(phase_1x + phi0[0])
        + 0.42 * amp * spec.load_factor * np.sin(2.0 * phase_1x + phi0[1])
        + 0.18 * amp * spec.load_factor * np.sin(3.0 * phase_1x + phi0[2])
        + 0.08 * amp * np.sin(4.0 * phase_1x + phi0[3])
    )

    # Low-level broadband structural background
    background = rng.normal(0.0, 0.04 * amp, size=len(t))
    return (vib + background).astype(np.float64)
