"""Integration tests for DigitalTwin, dataset generator, and plotting."""

import csv
from pathlib import Path

import numpy as np

from sim.dataset import DRIFT_PROFILES, generate_dataset
from sim.plots import generate_all_plots
from sim.twin import DigitalTwin


def test_digital_twin_end_to_end():
    twin = DigitalTwin(fs=10000.0)
    res = twin.simulate(
        duration_s=1.0,
        mode="heavy_load",
        fault_type="inner_race",
        fault_severity=1.1,
        drift_config=DRIFT_PROFILES["combined"],
        seed=42,
    )
    assert len(res.t) == 10000
    assert res.clean_signal.shape == (10000,)
    assert res.sensor_signal.shape == (10000,)
    assert res.temperature_c.shape == (10000,)
    assert res.metadata["has_drift"] is True
    assert not np.allclose(res.clean_signal, res.sensor_signal)


def test_generate_dataset_shapes_splits_and_files(tmp_path: Path):
    bundle = generate_dataset(
        fs=4000.0,
        duration_s=1.0,
        window_sec=0.5,
        hop_sec=0.25,
        modes=("idle", "nominal", "heavy_load"),
        fault_types=("healthy", "outer_race", "inner_race", "ball"),
        fault_severities=(0.8,),
        drift_profiles=("none", "bias_walk", "combined"),
        runs_per_combo=1,
        seed=123,
        out_dir=tmp_path,
    )

    # 3 modes * (1 healthy + 3 faults*1 sev) * 3 drifts = 36 runs; 3 windows per run = 108 windows
    assert bundle.X_sensor.shape == (108, 2000)
    assert bundle.X_clean.shape == (108, 2000)
    assert bundle.temperature.shape == (108, 2000)
    assert set(np.unique(bundle.y_fault)) == {0, 1, 2, 3}
    assert set(np.unique(bundle.y_mode)) == {0, 1, 2}
    assert set(np.unique(bundle.split)) == {"train", "val", "test"}

    # Ensure no run_id leaks across splits
    run_splits: dict[int, set[str]] = {}
    for row in bundle.manifest_rows:
        run_splits.setdefault(int(row["run_id"]), set()).add(str(row["split"]))
    assert all(len(s) == 1 for s in run_splits.values())

    npz_path = tmp_path / "dataset.npz"
    csv_path = tmp_path / "manifest.csv"
    assert npz_path.exists()
    assert csv_path.exists()

    loaded = np.load(npz_path)
    assert loaded["X_sensor"].shape == (108, 2000)
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 108


def test_generate_all_plots_smoke(tmp_path: Path):
    paths = generate_all_plots(out_dir=tmp_path, fs=5000.0)
    assert len(paths) == 4
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 1000
