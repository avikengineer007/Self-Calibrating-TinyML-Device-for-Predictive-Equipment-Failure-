"""Tests proving Python and fixed-point C feature extractors match within tolerance."""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from sim.twin import DigitalTwin
from tinyml.features import FeatureConfig, extract_features

FIRMWARE_DIR = Path(__file__).resolve().parent.parent / "firmware"
FE_N_FFT = 4096
FE_NUM_BANDS = 4
FE_NUM_PEAKS = 3


class FEContext(ctypes.Structure):
    _fields_ = [
        ("fs_hz", ctypes.c_int32),
        ("full_scale_g_q16", ctypes.c_int32),
        ("cos_q15", ctypes.c_int16 * (FE_N_FFT // 2)),
        ("sin_q15", ctypes.c_int16 * (FE_N_FFT // 2)),
        ("hann_q15", ctypes.c_int16 * FE_N_FFT),
        ("fft_re", ctypes.c_int32 * FE_N_FFT),
        ("fft_im", ctypes.c_int32 * FE_N_FFT),
        ("mag2_buf", ctypes.c_uint32 * (FE_N_FFT // 2 + 1)),
        ("work_q15", ctypes.c_int16 * FE_N_FFT),
    ]


class FEFeatures(ctypes.Structure):
    _fields_ = [
        ("rms_q16", ctypes.c_int32),
        ("kurtosis_q16", ctypes.c_int32),
        ("crest_factor_q16", ctypes.c_int32),
        ("band_energies_q24", ctypes.c_int32 * FE_NUM_BANDS),
        ("env_peak_mags_q24", ctypes.c_int32 * FE_NUM_PEAKS),
        ("env_peak_freqs_q16", ctypes.c_int32 * FE_NUM_PEAKS),
    ]


@pytest.fixture(scope="module")
def c_feature_lib(tmp_path_factory: pytest.TempPathFactory):
    """Compile firmware/feature_extractor.c to a shared library and bind ctypes."""
    build_dir = tmp_path_factory.mktemp("fe_c_build")
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_path = build_dir / f"feature_extractor{ext}"
    c_src = FIRMWARE_DIR / "feature_extractor.c"

    if shutil.which("gcc"):
        cmd = ["gcc", "-shared", "-O2", "-fPIC", str(c_src), "-o", str(lib_path), "-lm"]
    elif shutil.which("clang"):
        cmd = ["clang", "-shared", "-O2", "-fPIC", str(c_src), "-o", str(lib_path), "-lm"]
    else:
        cmd = [sys.executable, "-m", "ziglang", "cc", "-shared", "-O2", str(c_src), "-o", str(lib_path), "-lm"]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.fail(f"Failed to compile C feature extractor:\n{proc.stderr}")

    lib = ctypes.CDLL(str(lib_path))
    lib.fe_init.argtypes = [ctypes.POINTER(FEContext), ctypes.c_int32, ctypes.c_int32]
    lib.fe_init.restype = None
    lib.fe_extract_q15.argtypes = [
        ctypes.POINTER(FEContext),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int32,
        ctypes.POINTER(FEFeatures),
    ]
    lib.fe_extract_q15.restype = ctypes.c_int32
    return lib


def _run_c_extractor(lib, signal_g: np.ndarray, fs_hz: int = 10000, full_scale_g: float = 8.0) -> dict:
    ctx = FEContext()
    lib.fe_init(ctypes.byref(ctx), ctypes.c_int32(fs_hz), ctypes.c_int32(int(round(full_scale_g * 65536))))

    scaled = np.clip(np.round((signal_g / full_scale_g) * 32768.0), -32768, 32767).astype(np.int16)
    n = min(len(scaled), FE_N_FFT)
    buf = (ctypes.c_int16 * n)(*scaled[:n].tolist())
    out = FEFeatures()

    rc = lib.fe_extract_q15(ctypes.byref(ctx), buf, ctypes.c_int32(n), ctypes.byref(out))
    assert rc == 0

    return {
        "rms": out.rms_q16 / 65536.0,
        "kurtosis": out.kurtosis_q16 / 65536.0,
        "crest_factor": out.crest_factor_q16 / 65536.0,
        "band_energies": tuple(out.band_energies_q24[i] / float(1 << 24) for i in range(FE_NUM_BANDS)),
        "env_peak_mags": tuple(out.env_peak_mags_q24[i] / float(1 << 24) for i in range(FE_NUM_PEAKS)),
        "env_peak_freqs_hz": tuple(out.env_peak_freqs_q16[i] / 65536.0 for i in range(FE_NUM_PEAKS)),
    }


@pytest.mark.parametrize(
    ("mode", "fault_type", "severity", "seed"),
    [
        ("idle", "healthy", 0.0, 11),
        ("nominal", "healthy", 0.0, 22),
        ("heavy_load", "healthy", 0.0, 33),
        ("nominal", "outer_race", 1.2, 44),
        ("nominal", "inner_race", 1.2, 55),
        ("nominal", "ball", 1.2, 66),
    ],
)
def test_python_and_c_features_match_within_tolerance(c_feature_lib, mode, fault_type, severity, seed):
    twin = DigitalTwin(fs=10000.0)
    res = twin.simulate(
        duration_s=0.5,
        mode=mode,
        fault_type=fault_type,
        fault_severity=severity,
        seed=seed,
    )
    sig = res.sensor_signal[:4096]
    cfg = FeatureConfig(fs=10000.0, n_fft=4096, full_scale_g=8.0)

    py_feat = extract_features(sig, config=cfg)
    c_feat = _run_c_extractor(c_feature_lib, sig, fs_hz=10000, full_scale_g=8.0)

    assert c_feat["rms"] == pytest.approx(py_feat.rms, rel=0.01, abs=1e-3)
    assert c_feat["kurtosis"] == pytest.approx(py_feat.kurtosis, rel=0.02, abs=0.05)
    assert c_feat["crest_factor"] == pytest.approx(py_feat.crest_factor, rel=0.015, abs=0.02)

    for b_idx, (c_e, py_e) in enumerate(zip(c_feat["band_energies"], py_feat.band_energies)):
        assert c_e == pytest.approx(py_e, rel=0.03, abs=2e-4), f"Band {b_idx} mismatch"

    # Top envelope peak frequency & magnitude should match closely
    assert c_feat["env_peak_freqs_hz"][0] == pytest.approx(py_feat.env_peak_freqs_hz[0], abs=2.5)
    for p_idx, (c_m, py_m) in enumerate(zip(c_feat["env_peak_mags"], py_feat.env_peak_mags)):
        assert c_m == pytest.approx(py_m, rel=0.04, abs=2e-3), f"Env peak {p_idx} mag mismatch"
