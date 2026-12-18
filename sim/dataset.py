"""Labelled dataset generator for the rotating-machine digital twin."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from sim.bearing import BEARING_FAULTS, BearingFaultType
from sim.machine import OPERATING_MODES, OperatingModeName
from sim.sensor import DriftConfig
from sim.twin import DigitalTwin

DRIFT_PROFILES: dict[str, DriftConfig] = {
    "none": DriftConfig(noise_std=0.02),
    "bias_walk": DriftConfig(bias_walk_std=0.08, bias_linear_rate=0.04, noise_std=0.02),
    "scale_change": DriftConfig(scale_initial=0.92, scale_drift_rate=-0.04, scale_step_factor=0.85, noise_std=0.02),
    "temp_coeff": DriftConfig(temp_coeff_offset=0.012, temp_coeff_scale=-0.004, noise_std=0.02),
    "combined": DriftConfig(
        bias_walk_std=0.06,
        bias_linear_rate=0.03,
        scale_initial=0.95,
        scale_drift_rate=-0.03,
        temp_coeff_offset=0.01,
        temp_coeff_scale=-0.003,
        noise_std=0.03,
    ),
}

FAULT_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(BEARING_FAULTS)}
MODE_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(OPERATING_MODES)}
DRIFT_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(DRIFT_PROFILES)}


@dataclass
class DatasetBundle:
    """In-memory representation of a windowed labelled dataset."""

    X_sensor: np.ndarray
    X_clean: np.ndarray
    temperature: np.ndarray
    y_fault: np.ndarray
    y_mode: np.ndarray
    y_drift: np.ndarray
    split: np.ndarray
    manifest_rows: list[dict[str, object]]


def _window_slices(n_samples: int, win_len: int, hop_len: int) -> list[tuple[int, int]]:
    if win_len > n_samples:
        raise ValueError(f"Window length ({win_len}) exceeds signal length ({n_samples}).")
    return [(start, start + win_len) for start in range(0, n_samples - win_len + 1, hop_len)]


def generate_dataset(
    fs: float = 10000.0,
    duration_s: float = 2.0,
    window_sec: float = 0.5,
    hop_sec: float = 0.25,
    modes: Sequence[OperatingModeName] = OPERATING_MODES,
    fault_types: Sequence[BearingFaultType] = BEARING_FAULTS,
    fault_severities: Sequence[float] = (0.7, 1.2),
    drift_profiles: Sequence[str] = tuple(DRIFT_PROFILES.keys()),
    runs_per_combo: int = 1,
    seed: int = 42,
    out_dir: str | Path | None = None,
) -> DatasetBundle:
    """Generate a labelled windowed dataset across modes, bearing faults, and drift profiles.

    Splits (`train`, `val`, `test`) are assigned per simulation run to prevent window leakage.
    """
    if window_sec <= 0 or hop_sec <= 0:
        raise ValueError("window_sec and hop_sec must be positive.")
    if runs_per_combo <= 0:
        raise ValueError("runs_per_combo must be positive.")

    win_len = int(round(window_sec * fs))
    hop_len = int(round(hop_sec * fs))
    twin = DigitalTwin(fs=fs)
    rng = np.random.default_rng(seed)

    x_sensor_list: list[np.ndarray] = []
    x_clean_list: list[np.ndarray] = []
    temp_list: list[np.ndarray] = []
    y_fault_list: list[int] = []
    y_mode_list: list[int] = []
    y_drift_list: list[int] = []
    split_list: list[str] = []
    manifest_rows: list[dict[str, object]] = []

    run_id = 0
    for mode in modes:
        for fault in fault_types:
            severities = (0.0,) if fault == "healthy" else tuple(fault_severities)
            for severity in severities:
                for drift_name in drift_profiles:
                    if drift_name not in DRIFT_PROFILES:
                        raise ValueError(f"Unknown drift profile {drift_name!r}.")
                    drift_cfg = DRIFT_PROFILES[drift_name]

                    for _ in range(runs_per_combo):
                        run_seed = int(rng.integers(0, 2**31 - 1))
                        res = twin.simulate(
                            duration_s=duration_s,
                            mode=mode,
                            fault_type=fault,
                            fault_severity=severity,
                            drift_config=drift_cfg,
                            seed=run_seed,
                        )

                        # Deterministic 70/15/15 split by run_id
                        mod10 = run_id % 10
                        if mod10 < 7:
                            split = "train"
                        elif mod10 < 9:
                            split = "val"
                        else:
                            split = "test"

                        windows = _window_slices(len(res.t), win_len, hop_len)
                        for win_idx, (s, e) in enumerate(windows):
                            seg_sensor = res.sensor_signal[s:e]
                            seg_clean = res.clean_signal[s:e]
                            seg_temp = res.temperature_c[s:e]

                            x_sensor_list.append(seg_sensor.astype(np.float32))
                            x_clean_list.append(seg_clean.astype(np.float32))
                            temp_list.append(seg_temp.astype(np.float32))
                            y_fault_list.append(FAULT_TO_IDX[fault])
                            y_mode_list.append(MODE_TO_IDX[mode])
                            y_drift_list.append(DRIFT_TO_IDX[drift_name])
                            split_list.append(split)

                            manifest_rows.append(
                                {
                                    "sample_idx": len(manifest_rows),
                                    "run_id": run_id,
                                    "window_idx": win_idx,
                                    "split": split,
                                    "mode": mode,
                                    "rpm": res.mode.rpm,
                                    "fault_type": fault,
                                    "fault_severity": severity,
                                    "drift_profile": drift_name,
                                    "mean_temp_c": round(float(np.mean(seg_temp)), 3),
                                    "rms_clean_g": round(float(np.sqrt(np.mean(seg_clean**2))), 5),
                                    "rms_sensor_g": round(float(np.sqrt(np.mean(seg_sensor**2))), 5),
                                    "mean_sensor_g": round(float(np.mean(seg_sensor)), 5),
                                }
                            )
                        run_id += 1

    bundle = DatasetBundle(
        X_sensor=np.stack(x_sensor_list, axis=0),
        X_clean=np.stack(x_clean_list, axis=0),
        temperature=np.stack(temp_list, axis=0),
        y_fault=np.array(y_fault_list, dtype=np.int64),
        y_mode=np.array(y_mode_list, dtype=np.int64),
        y_drift=np.array(y_drift_list, dtype=np.int64),
        split=np.array(split_list),
        manifest_rows=manifest_rows,
    )

    if out_dir is not None:
        save_dataset(bundle, out_dir, fs=fs)

    return bundle


def save_dataset(bundle: DatasetBundle, out_dir: str | Path, fs: float) -> tuple[Path, Path]:
    """Save DatasetBundle to `dataset.npz` and `manifest.csv`."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    npz_path = out_path / "dataset.npz"
    np.savez_compressed(
        npz_path,
        X_sensor=bundle.X_sensor,
        X_clean=bundle.X_clean,
        temperature=bundle.temperature,
        y_fault=bundle.y_fault,
        y_mode=bundle.y_mode,
        y_drift=bundle.y_drift,
        split=bundle.split,
        fs=np.array([fs], dtype=np.float64),
        fault_names=np.array(BEARING_FAULTS),
        mode_names=np.array(OPERATING_MODES),
        drift_names=np.array(tuple(DRIFT_PROFILES.keys())),
    )

    csv_path = out_path / "manifest.csv"
    if bundle.manifest_rows:
        fieldnames = list(bundle.manifest_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(bundle.manifest_rows)

    return npz_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate labelled vibration dataset from digital twin.")
    parser.add_argument("--out-dir", type=Path, default=Path("sim/outputs/datasets"))
    parser.add_argument("--fs", type=float, default=10000.0)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--window-sec", type=float, default=0.5)
    parser.add_argument("--hop-sec", type=float, default=0.25)
    parser.add_argument("--runs-per-combo", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bundle = generate_dataset(
        fs=args.fs,
        duration_s=args.duration,
        window_sec=args.window_sec,
        hop_sec=args.hop_sec,
        runs_per_combo=args.runs_per_combo,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    print(
        f"Saved dataset to {args.out_dir}: "
        f"X_sensor={bundle.X_sensor.shape}, windows={len(bundle.y_fault)}"
    )


if __name__ == "__main__":
    main()
