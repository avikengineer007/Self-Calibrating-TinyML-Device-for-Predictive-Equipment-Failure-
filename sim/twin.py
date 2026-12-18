"""High-level DigitalTwin orchestrator combining machine modes, bearing faults, and sensor drift."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sim.bearing import (
    BearingDefectFrequencies,
    BearingFaultType,
    BearingGeometry,
    compute_defect_frequencies,
    synthesize_bearing_fault,
)
from sim.machine import (
    OperatingModeName,
    OperatingModeSpec,
    get_operating_mode,
    synthesize_machine_vibration,
)
from sim.sensor import (
    DriftConfig,
    apply_sensor_model,
    generate_temperature_profile,
)


@dataclass
class SimulationResult:
    """Container for a single digital twin simulation run."""

    t: np.ndarray
    fs: float
    clean_signal: np.ndarray
    sensor_signal: np.ndarray
    temperature_c: np.ndarray
    machine_baseline: np.ndarray
    fault_component: np.ndarray
    drift_components: dict[str, np.ndarray]
    mode: OperatingModeSpec
    fault_type: BearingFaultType
    fault_severity: float
    defect_frequencies: BearingDefectFrequencies
    drift_config: DriftConfig
    metadata: dict[str, Any] = field(default_factory=dict)


class DigitalTwin:
    """Rotating-machine vibration digital twin with fault and sensor-drift injection."""

    def __init__(
        self,
        fs: float = 10000.0,
        bearing_geometry: BearingGeometry | None = None,
        resonance_hz: float = 2800.0,
        damping_ratio: float = 0.04,
    ) -> None:
        if fs <= 0:
            raise ValueError("Sampling rate fs must be positive.")
        self.fs = float(fs)
        self.bearing_geometry = bearing_geometry or BearingGeometry()
        self.resonance_hz = float(resonance_hz)
        self.damping_ratio = float(damping_ratio)

    def simulate(
        self,
        duration_s: float = 2.0,
        mode: OperatingModeName = "nominal",
        fault_type: BearingFaultType = "healthy",
        fault_severity: float = 1.0,
        drift_config: DriftConfig | None = None,
        seed: int | None = None,
    ) -> SimulationResult:
        """Run a full vibration simulation for the specified operating mode, fault, and drift."""
        if duration_s <= 0:
            raise ValueError("duration_s must be positive.")

        rng = np.random.default_rng(seed)
        n_samples = int(round(duration_s * self.fs))
        t = np.arange(n_samples, dtype=np.float64) / self.fs

        mode_spec = get_operating_mode(mode)
        drift_cfg = drift_config or DriftConfig()

        machine_baseline = synthesize_machine_vibration(t, mode=mode, rng=rng)
        # Scale fault energy mildly with machine load factor
        effective_severity = fault_severity * (0.65 + 0.35 * mode_spec.load_factor)
        fault_component = synthesize_bearing_fault(
            t=t,
            shaft_hz=mode_spec.shaft_hz,
            fault_type=fault_type,
            severity=effective_severity,
            geometry=self.bearing_geometry,
            resonance_hz=self.resonance_hz,
            damping_ratio=self.damping_ratio,
            rng=rng,
        )
        clean_signal = machine_baseline + fault_component

        temperature_c = generate_temperature_profile(
            t=t,
            base_temp_c=mode_spec.ambient_temp_c,
            temp_rise_c=mode_spec.temp_rise_c,
            rng=rng,
        )

        sensor_signal, drift_components = apply_sensor_model(
            clean_signal=clean_signal,
            t=t,
            temperature_c=temperature_c,
            config=drift_cfg,
            rng=rng,
        )

        defect_freqs = compute_defect_frequencies(mode_spec.shaft_hz, self.bearing_geometry)

        return SimulationResult(
            t=t,
            fs=self.fs,
            clean_signal=clean_signal,
            sensor_signal=sensor_signal,
            temperature_c=temperature_c,
            machine_baseline=machine_baseline,
            fault_component=fault_component,
            drift_components=drift_components,
            mode=mode_spec,
            fault_type=fault_type,
            fault_severity=float(fault_severity),
            defect_frequencies=defect_freqs,
            drift_config=drift_cfg,
            metadata={
                "seed": seed,
                "duration_s": float(duration_s),
                "has_drift": drift_cfg.has_drift(),
            },
        )
