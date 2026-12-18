"""Unit tests for resampling, CWRULoader, and NASAIMSLoader."""

from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat

from data.cwru import CWRULoader
from data.ims import IMSRunConfig, NASAIMSLoader
from data.resampling import DEVICE_SAMPLING_RATE_HZ, resample_signal, window_signal


@pytest.mark.parametrize("src_fs", [12000.0, 48000.0, 20480.0])
def test_resample_preserves_frequency_and_target_length(src_fs: float):
    duration = 1.0
    t = np.arange(0, duration, 1.0 / src_fs)
    tone_hz = 120.0
    sig = np.sin(2.0 * np.pi * tone_hz * t)

    out = resample_signal(sig, src_fs=src_fs, dst_fs=DEVICE_SAMPLING_RATE_HZ)
    assert len(out) == int(round(duration * DEVICE_SAMPLING_RATE_HZ))

    freqs = np.fft.rfftfreq(len(out), d=1.0 / DEVICE_SAMPLING_RATE_HZ)
    mag = np.abs(np.fft.rfft(out))
    peak_hz = freqs[int(np.argmax(mag))]
    assert peak_hz == pytest.approx(tone_hz, abs=1.5)


def test_window_signal_shape():
    sig = np.zeros(10000, dtype=np.float32)  # 1.0 s at 10 kHz
    wins = window_signal(sig, fs=DEVICE_SAMPLING_RATE_HZ, window_sec=0.5, hop_sec=0.25)
    assert wins.shape == (3, 5000)
    assert wins.dtype == np.float32


def test_cwru_loader_resamples_and_keeps_faults_out_of_train(tmp_path: Path):
    # Create synthetic CWRU .mat files: 48k normal (97, 98, 99, 100) + 12k faults (105, 118, 130, 209)
    specs = [
        ("97.mat", "X097_DE_time", "X097RPM", 48000, 1797),
        ("98.mat", "X098_DE_time", "X098RPM", 48000, 1772),
        ("99.mat", "X099_DE_time", "X099RPM", 48000, 1750),
        ("100.mat", "X100_DE_time", "X100RPM", 48000, 1730),
        ("105.mat", "X105_DE_time", "X105RPM", 12000, 1797),
        ("118.mat", "X118_DE_time", "X118RPM", 12000, 1797),
        ("130.mat", "X130_DE_time", "X130RPM", 12000, 1797),
        ("209.mat", "X209_DE_time", "X209RPM", 12000, 1797),
    ]
    rng = np.random.default_rng(10)
    for fname, key, rpm_key, fs, rpm in specs:
        sig = rng.normal(0.0, 0.2, size=(fs, 1))  # 1.0 s at src_fs
        savemat(tmp_path / fname, {key: sig, rpm_key: np.array([[rpm]])})

    loader = CWRULoader(root_dir=tmp_path, target_fs=DEVICE_SAMPLING_RATE_HZ)
    out = loader.load_windows(window_sec=0.5, hop_sec=0.25)

    X = out["X"]
    y_fault = out["y_fault"]
    split = out["split"]

    # 8 files * 1.0s each -> 3 windows per file = 24 windows of 5000 samples (10 kHz)
    assert X.shape == (24, 5000)
    assert out["fs"] == DEVICE_SAMPLING_RATE_HZ

    train_mask = split == "train"
    assert np.any(train_mask)
    # Critical invariant: zero fault-ful data in train
    assert np.all(y_fault[train_mask] == "healthy")
    # Fault-ful data is present in val/test
    assert set(y_fault[~train_mask]) >= {"inner_race", "ball", "outer_race"}


def test_nasa_ims_loader_chronological_and_healthy_only_train(tmp_path: Path):
    # Create 10 chronological 1-second snapshots at 20,480 Hz with 4 channels
    timestamps = [
        "2004.02.12.10.32.39",
        "2004.02.12.10.42.39",
        "2004.02.12.10.52.39",
        "2004.02.12.11.02.39",
        "2004.02.12.11.12.39",
        "2004.02.12.11.22.39",
        "2004.02.12.11.32.39",
        "2004.02.12.11.42.39",
        "2004.02.12.11.52.39",
        "2004.02.12.12.02.39",
    ]
    rng = np.random.default_rng(55)
    # Write in reverse order to verify chronological sorting
    for i, ts in enumerate(reversed(timestamps)):
        data = rng.normal(0.0, 0.1 * (1.0 + 0.2 * i), size=(20480, 4))
        np.savetxt(tmp_path / ts, data, delimiter="\t", fmt="%.5f")

    cfg = IMSRunConfig(src_fs=20480.0, channel_idx=1, train_end_frac=0.30, val_end_frac=0.55)
    loader = NASAIMSLoader(run_dir=tmp_path, target_fs=DEVICE_SAMPLING_RATE_HZ, config=cfg)
    out = loader.load_windows(window_sec=0.5, hop_sec=0.25)

    X = out["X"]
    phase = out["phase"]
    split = out["split"]
    progress = out["life_progress"]

    # 10 files * 3 windows = 30 windows of 5000 samples
    assert X.shape == (30, 5000)
    assert out["fs"] == DEVICE_SAMPLING_RATE_HZ

    # Verify chronological order in life_progress
    assert np.all(np.diff(progress) >= 0.0)

    # Critical invariant: train contains strictly healthy early baseline
    train_mask = split == "train"
    assert np.any(train_mask)
    assert np.all(phase[train_mask] == "healthy")
    assert np.max(progress[train_mask]) < cfg.train_end_frac
    assert "test" in set(split) and "val" in set(split)
