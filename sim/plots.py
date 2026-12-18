"""Diagnostic plotting utilities for the rotating-machine digital twin."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

from sim.bearing import BEARING_FAULTS
from sim.dataset import DRIFT_PROFILES, DatasetBundle, generate_dataset
from sim.machine import OPERATING_MODES
from sim.sensor import DriftConfig
from sim.twin import DigitalTwin


def _compute_fft(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(signal)
    window = np.hanning(n)
    sig_zm = (signal - np.mean(signal)) * window
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = (2.0 / np.sum(window)) * np.abs(np.fft.rfft(sig_zm))
    return freqs, mag


def plot_operating_modes(out_path: Path, fs: float = 10000.0, seed: int = 7) -> Path:
    """Plot healthy baseline vibration across the 3 operating modes (time + FFT)."""
    twin = DigitalTwin(fs=fs)
    fig, axes = plt.subplots(len(OPERATING_MODES), 2, figsize=(12, 8), constrained_layout=True)

    for row, mode in enumerate(OPERATING_MODES):
        res = twin.simulate(duration_s=1.5, mode=mode, fault_type="healthy", drift_config=DriftConfig(noise_std=0.015), seed=seed + row)
        freqs, mag = _compute_fft(res.sensor_signal, fs)

        ax_t = axes[row, 0]
        mask_t = res.t <= 0.25
        ax_t.plot(res.t[mask_t], res.sensor_signal[mask_t], lw=0.9, color="#1f77b4")
        ax_t.set_title(f"{mode.replace('_', ' ').title()} ({res.mode.rpm:.0f} RPM / {res.mode.shaft_hz:.0f} Hz)")
        ax_t.set_xlabel("Time (s)")
        ax_t.set_ylabel("Accel (g)")
        ax_t.grid(True, alpha=0.3)

        ax_f = axes[row, 1]
        mask_f = freqs <= 250.0
        ax_f.plot(freqs[mask_f], mag[mask_f], lw=1.0, color="#d62728")
        for mult in (1, 2, 3):
            ax_f.axvline(mult * res.mode.shaft_hz, color="gray", ls="--", lw=0.8, alpha=0.7)
        ax_f.set_title(f"Low-Frequency Shaft Harmonics ({mode})")
        ax_f.set_xlabel("Frequency (Hz)")
        ax_f.set_ylabel("Amplitude (g)")
        ax_f.grid(True, alpha=0.3)

    fig.suptitle("Healthy Baseline Across Operating Modes", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_bearing_faults(out_path: Path, fs: float = 10000.0, seed: int = 19) -> Path:
    """Plot time waveform and Hilbert envelope spectrum for healthy and 3 bearing faults."""
    twin = DigitalTwin(fs=fs)
    fig, axes = plt.subplots(len(BEARING_FAULTS), 2, figsize=(12, 10), constrained_layout=True)

    for row, fault in enumerate(BEARING_FAULTS):
        res = twin.simulate(
            duration_s=2.0,
            mode="nominal",
            fault_type=fault,
            fault_severity=1.2 if fault != "healthy" else 0.0,
            drift_config=DriftConfig(noise_std=0.02),
            seed=seed + row,
        )
        envelope = np.abs(hilbert(res.sensor_signal - np.mean(res.sensor_signal)))
        freqs, env_mag = _compute_fft(envelope, fs)

        ax_t = axes[row, 0]
        mask_t = res.t <= 0.15
        ax_t.plot(res.t[mask_t], res.sensor_signal[mask_t], lw=0.8, color="#2ca02c")
        ax_t.set_title(f"Waveform: {fault.replace('_', ' ').title()}")
        ax_t.set_xlabel("Time (s)")
        ax_t.set_ylabel("Accel (g)")
        ax_t.grid(True, alpha=0.3)

        ax_e = axes[row, 1]
        mask_f = (freqs >= 5.0) & (freqs <= 250.0)
        ax_e.plot(freqs[mask_f], env_mag[mask_f], lw=1.0, color="#9467bd")
        df = res.defect_frequencies
        if fault == "outer_race":
            ax_e.axvline(df.bpfo, color="#d62728", ls="--", lw=1.1, label=f"BPFO={df.bpfo:.1f} Hz")
            ax_e.legend(loc="upper right", fontsize=8)
        elif fault == "inner_race":
            ax_e.axvline(df.bpfi, color="#d62728", ls="--", lw=1.1, label=f"BPFI={df.bpfi:.1f} Hz")
            ax_e.legend(loc="upper right", fontsize=8)
        elif fault == "ball":
            ax_e.axvline(df.bsf, color="#d62728", ls="--", lw=1.1, label=f"BSF={df.bsf:.1f} Hz")
            ax_e.legend(loc="upper right", fontsize=8)
        ax_e.set_title(f"Envelope Spectrum: {fault.replace('_', ' ').title()}")
        ax_e.set_xlabel("Frequency (Hz)")
        ax_e.set_ylabel("Envelope Amp (g)")
        ax_e.grid(True, alpha=0.3)

    fig.suptitle("Bearing Fault Signatures (Nominal 1800 RPM)", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_sensor_drift(out_path: Path, fs: float = 10000.0, seed: int = 31) -> Path:
    """Plot clean vs. drifted sensor signals and underlying drift trajectories."""
    twin = DigitalTwin(fs=fs)
    profiles = ("bias_walk", "scale_change", "temp_coeff", "combined")
    fig, axes = plt.subplots(len(profiles), 2, figsize=(12, 10), constrained_layout=True)

    for row, name in enumerate(profiles):
        res = twin.simulate(
            duration_s=3.0,
            mode="nominal",
            fault_type="outer_race",
            fault_severity=0.8,
            drift_config=DRIFT_PROFILES[name],
            seed=seed + row,
        )
        # Downsample for clean visual envelope over 3s
        step = 10
        ax_s = axes[row, 0]
        ax_s.plot(res.t[::step], res.clean_signal[::step], lw=0.7, alpha=0.6, label="Clean", color="#1f77b4")
        ax_s.plot(res.t[::step], res.sensor_signal[::step], lw=0.7, alpha=0.75, label="Drifted Sensor", color="#ff7f0e")
        ax_s.set_title(f"Signal Comparison: {name}")
        ax_s.set_xlabel("Time (s)")
        ax_s.set_ylabel("Accel (g)")
        ax_s.legend(loc="upper right", fontsize=8)
        ax_s.grid(True, alpha=0.3)

        ax_d = axes[row, 1]
        total_offset = res.drift_components["bias_walk"] + res.drift_components["temp_offset"]
        ax_d.plot(res.t[::step], total_offset[::step], lw=1.1, label="Total Offset (g)", color="#d62728")
        ax_d2 = ax_d.twinx()
        ax_d2.plot(res.t[::step], res.drift_components["gain"][::step], lw=1.1, ls="--", label="Gain", color="#2ca02c")
        ax_d.set_title(f"Drift Components: {name}")
        ax_d.set_xlabel("Time (s)")
        ax_d.set_ylabel("Offset (g)", color="#d62728")
        ax_d2.set_ylabel("Gain", color="#2ca02c")
        ax_d.grid(True, alpha=0.3)

    fig.suptitle("Injectable Sensor Drift Mechanisms", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_dataset_overview(bundle: DatasetBundle, out_path: Path) -> Path:
    """Plot summary statistics of a generated DatasetBundle."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)

    # 1. Window counts by fault type
    fault_counts = [int(np.sum(bundle.y_fault == i)) for i in range(len(BEARING_FAULTS))]
    axes[0].bar(BEARING_FAULTS, fault_counts, color=["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"])
    axes[0].set_title("Windows by Fault Class")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, axis="y", alpha=0.3)

    # 2. RMS clean vs RMS sensor
    rms_clean = np.sqrt(np.mean(bundle.X_clean**2, axis=1))
    rms_sensor = np.sqrt(np.mean(bundle.X_sensor**2, axis=1))
    scatter = axes[1].scatter(rms_clean, rms_sensor, c=bundle.y_drift, cmap="viridis", s=12, alpha=0.7)
    lims = [0, max(float(np.max(rms_clean)), float(np.max(rms_sensor))) * 1.05]
    axes[1].plot(lims, lims, "k--", lw=0.9, label="Ideal (y=x)")
    axes[1].set_title("Clean vs. Sensor RMS (colored by drift)")
    axes[1].set_xlabel("Clean RMS (g)")
    axes[1].set_ylabel("Sensor RMS (g)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.colorbar(scatter, ax=axes[1], label="Drift ID")

    # 3. Mean sensor offset vs temperature
    mean_offset = np.mean(bundle.X_sensor - bundle.X_clean, axis=1)
    mean_temp = np.mean(bundle.temperature, axis=1)
    axes[2].scatter(mean_temp, mean_offset, c=bundle.y_mode, cmap="plasma", s=12, alpha=0.7)
    axes[2].set_title("Mean Sensor Bias vs. Temperature")
    axes[2].set_xlabel("Mean Temperature (°C)")
    axes[2].set_ylabel("Mean Error (g)")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Labelled Dataset Overview", fontsize=13, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_all_plots(out_dir: str | Path = "sim/outputs/plots", fs: float = 10000.0) -> list[Path]:
    """Generate all diagnostic plots and return their file paths."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    bundle = generate_dataset(fs=fs, duration_s=1.5, window_sec=0.5, hop_sec=0.25, runs_per_combo=1, seed=42)
    paths = [
        plot_operating_modes(out_path / "01_operating_modes.png", fs=fs),
        plot_bearing_faults(out_path / "02_bearing_faults_envelope.png", fs=fs),
        plot_sensor_drift(out_path / "03_sensor_drift_mechanisms.png", fs=fs),
        plot_dataset_overview(bundle, out_path / "04_dataset_overview.png"),
    ]
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate diagnostic vibration & drift plots.")
    parser.add_argument("--out-dir", type=Path, default=Path("sim/outputs/plots"))
    parser.add_argument("--fs", type=float, default=10000.0)
    args = parser.parse_args()

    paths = generate_all_plots(out_dir=args.out_dir, fs=args.fs)
    for p in paths:
        print(f"Saved plot: {p}")


if __name__ == "__main__":
    main()
