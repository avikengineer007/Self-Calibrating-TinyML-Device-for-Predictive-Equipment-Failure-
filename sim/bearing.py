"""Bearing geometry, characteristic defect frequencies, and fault impulse synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

BearingFaultType = Literal["healthy", "outer_race", "inner_race", "ball"]
BEARING_FAULTS: tuple[BearingFaultType, ...] = ("healthy", "outer_race", "inner_race", "ball")


@dataclass(frozen=True)
class BearingGeometry:
    """Rolling-element bearing geometry parameters (default: SKF 6205-like)."""

    n_balls: int = 9
    ball_diameter_mm: float = 7.94
    pitch_diameter_mm: float = 39.04
    contact_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.n_balls <= 0:
            raise ValueError("n_balls must be positive.")
        if self.ball_diameter_mm <= 0 or self.pitch_diameter_mm <= 0:
            raise ValueError("Bearing diameters must be positive.")
        if self.ball_diameter_mm >= self.pitch_diameter_mm:
            raise ValueError("ball_diameter_mm must be smaller than pitch_diameter_mm.")


@dataclass(frozen=True)
class BearingDefectFrequencies:
    """Characteristic bearing defect frequencies in Hz."""

    shaft_hz: float
    ftf: float   # Fundamental Train (cage) Frequency
    bpfo: float  # Ball Pass Frequency Outer race
    bpfi: float  # Ball Pass Frequency Inner race
    bsf: float   # Ball Spin Frequency


def compute_defect_frequencies(
    shaft_hz: float,
    geometry: BearingGeometry | None = None,
) -> BearingDefectFrequencies:
    """Compute FTF, BPFO, BPFI, and BSF from shaft rotational frequency and bearing geometry."""
    if shaft_hz <= 0:
        raise ValueError("shaft_hz must be positive.")
    geom = geometry or BearingGeometry()
    alpha = np.deg2rad(geom.contact_angle_deg)
    ratio = (geom.ball_diameter_mm / geom.pitch_diameter_mm) * float(np.cos(alpha))

    ftf = 0.5 * shaft_hz * (1.0 - ratio)
    bpfo = 0.5 * geom.n_balls * shaft_hz * (1.0 - ratio)
    bpfi = 0.5 * geom.n_balls * shaft_hz * (1.0 + ratio)
    bsf = (geom.pitch_diameter_mm / (2.0 * geom.ball_diameter_mm)) * shaft_hz * (1.0 - ratio**2)

    return BearingDefectFrequencies(
        shaft_hz=float(shaft_hz),
        ftf=float(ftf),
        bpfo=float(bpfo),
        bpfi=float(bpfi),
        bsf=float(bsf),
    )


def synthesize_bearing_fault(
    t: np.ndarray,
    shaft_hz: float,
    fault_type: BearingFaultType = "healthy",
    severity: float = 1.0,
    geometry: BearingGeometry | None = None,
    resonance_hz: float = 2800.0,
    damping_ratio: float = 0.04,
    slip_jitter: float = 0.015,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a bearing defect vibration signal via damped structural resonance impulses.

    Parameters
    ----------
    t : np.ndarray
        Monotonically increasing 1D time vector in seconds.
    shaft_hz : float
        Shaft rotational frequency in Hz.
    fault_type : {"healthy", "outer_race", "inner_race", "ball"}
        Type of bearing fault to inject.
    severity : float
        Non-negative fault severity multiplier (0.0 -> healthy).
    geometry : BearingGeometry, optional
        Bearing geometry used to compute characteristic defect frequencies.
    resonance_hz : float
        Structural housing resonance frequency excited by each impact (Hz).
    damping_ratio : float
        Viscous damping ratio of the structural resonance (0 < zeta < 1).
    slip_jitter : float
        Fractional timing jitter on impulse periods to model roller slip.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.
    """
    if fault_type not in BEARING_FAULTS:
        raise ValueError(f"Unknown fault_type {fault_type!r}. Expected one of {BEARING_FAULTS}.")
    if severity < 0:
        raise ValueError("severity must be non-negative.")
    if fault_type == "healthy" or severity == 0.0 or len(t) == 0:
        return np.zeros_like(t, dtype=np.float64)

    rng = rng or np.random.default_rng()
    freqs = compute_defect_frequencies(shaft_hz, geometry)

    if fault_type == "outer_race":
        defect_hz = freqs.bpfo
        mod_hz = 0.0
        mod_depth = 0.0
        base_amp = 0.85
    elif fault_type == "inner_race":
        defect_hz = freqs.bpfi
        mod_hz = shaft_hz
        mod_depth = 0.55
        base_amp = 0.90
    else:  # "ball"
        defect_hz = freqs.bsf
        mod_hz = freqs.ftf
        mod_depth = 0.40
        base_amp = 0.70

    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    duration = float(t[-1] - t[0]) + dt
    period = 1.0 / defect_hz

    # Build impulse arrival times with optional slip jitter
    n_est = int(np.ceil(duration * defect_hz)) + 2
    intervals = period * (1.0 + rng.normal(0.0, slip_jitter, size=n_est))
    intervals = np.clip(intervals, 0.5 * period, 1.5 * period)
    arrival_times = t[0] + np.cumsum(intervals) - intervals[0] * rng.uniform(0.0, 1.0)
    arrival_times = arrival_times[(arrival_times >= t[0]) & (arrival_times <= t[-1])]

    impulse_train = np.zeros_like(t, dtype=np.float64)
    if len(arrival_times) > 0:
        indices = np.round((arrival_times - t[0]) / dt).astype(int)
        indices = np.clip(indices, 0, len(t) - 1)
        amps = base_amp * severity * rng.uniform(0.85, 1.15, size=len(indices))
        if mod_hz > 0.0:
            amps = amps * (1.0 + mod_depth * np.cos(2.0 * np.pi * mod_hz * arrival_times))
        np.add.at(impulse_train, indices, amps)

    # Damped SDOF structural resonance impulse response
    omega_n = 2.0 * np.pi * resonance_hz
    zeta = float(np.clip(damping_ratio, 1e-4, 0.95))
    omega_d = omega_n * np.sqrt(1.0 - zeta**2)
    decay_time = 6.0 / (zeta * omega_n)
    kernel_len = max(8, min(len(t), int(np.ceil(decay_time / dt))))
    tau = np.arange(kernel_len, dtype=np.float64) * dt
    kernel = np.exp(-zeta * omega_n * tau) * np.sin(omega_d * tau)

    response = np.convolve(impulse_train, kernel, mode="full")[: len(t)]
    return response.astype(np.float64)
