"""Tests for Stage 1 (Wideband HAL) and Stage 2 (Sensor Self-Health in C & Python)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from ml.self_health import SelfHealthConfig, check_sensor_health

FIRMWARE_DIR = Path(__file__).resolve().parent.parent / "firmware"


class HalConfigC(ctypes.Structure):
    _fields_ = [
        ("fs_hz", ctypes.c_uint32),
        ("bandwidth_hz", ctypes.c_uint32),
        ("full_scale_g", ctypes.c_uint8),
        ("enable_mic", ctypes.c_uint8),
        ("enable_current", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
    ]


class HalFrameC(ctypes.Structure):
    _fields_ = [
        ("accel_q15", ctypes.c_int16 * 3),
        ("temp_c_q16", ctypes.c_int32),
        ("mic_q15", ctypes.c_int16),
        ("current_amps_q16", ctypes.c_int32),
        ("timestamp_us", ctypes.c_uint32),
    ]


class SHConfigC(ctypes.Structure):
    _fields_ = [
        ("min_ptp_q15", ctypes.c_int32),
        ("sat_thresh_q15", ctypes.c_int32),
        ("max_sat_pct_q16", ctypes.c_int32),
        ("max_diff_rms_q15", ctypes.c_int32),
        ("min_temp_c_q16", ctypes.c_int32),
        ("max_temp_c_q16", ctypes.c_int32),
        ("active_current_q16", ctypes.c_int32),
        ("min_active_ac_q15", ctypes.c_int32),
    ]


class SHResultC(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
        ("ptp_q15", ctypes.c_int32),
        ("sat_count", ctypes.c_int32),
        ("diff_rms_q15", ctypes.c_int32),
    ]


@pytest.fixture(scope="module")
def hal_and_sh_lib(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("hal_sh_build")
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_path = build_dir / f"hal_sh{ext}"
    srcs = [str(FIRMWARE_DIR / "hal.c"), str(FIRMWARE_DIR / "self_health.c")]

    if shutil.which("gcc"):
        cmd = ["gcc", "-shared", "-O2", "-fPIC", *srcs, "-o", str(lib_path)]
    elif shutil.which("clang"):
        cmd = ["clang", "-shared", "-O2", "-fPIC", *srcs, "-o", str(lib_path)]
    else:
        cmd = [sys.executable, "-m", "ziglang", "cc", "-shared", "-O2", *srcs, "-o", str(lib_path)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.fail(f"Failed to compile HAL/self_health:\n{proc.stderr}")

    lib = ctypes.CDLL(str(lib_path))
    lib.hal_default_config.argtypes = [ctypes.POINTER(HalConfigC)]
    lib.hal_init.argtypes = [ctypes.POINTER(HalConfigC)]
    lib.hal_init.restype = ctypes.c_int32
    lib.hal_read_frame.argtypes = [ctypes.POINTER(HalConfigC), ctypes.POINTER(HalFrameC), ctypes.POINTER(HalFrameC)]
    lib.hal_read_frame.restype = ctypes.c_int32

    lib.sh_default_config.argtypes = [ctypes.POINTER(SHConfigC)]
    lib.sh_check_q15.argtypes = [
        ctypes.POINTER(SHConfigC),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint8,
        ctypes.POINTER(SHResultC),
    ]
    lib.sh_check_q15.restype = ctypes.c_int32
    return lib


def test_hal_wideband_validation_and_optional_channels(hal_and_sh_lib):
    cfg = HalConfigC()
    hal_and_sh_lib.hal_default_config(ctypes.byref(cfg))
    assert cfg.fs_hz == 16000
    assert cfg.bandwidth_hz >= 6000
    assert hal_and_sh_lib.hal_init(ctypes.byref(cfg)) == 0

    # Reject sampling rate below Nyquist (2 * 6000 Hz)
    bad_cfg = HalConfigC(fs_hz=10000, bandwidth_hz=6000, full_scale_g=8, enable_mic=0, enable_current=0)
    assert hal_and_sh_lib.hal_init(ctypes.byref(bad_cfg)) == -1

    # Re-init valid with optional channels disabled -> mic & current masked to 0
    assert hal_and_sh_lib.hal_init(ctypes.byref(cfg)) == 0
    mock = HalFrameC(accel_q15=(100, -100, 4096), temp_c_q16=45 << 16, mic_q15=500, current_amps_q16=5 << 16, timestamp_us=1234)
    out = HalFrameC()
    assert hal_and_sh_lib.hal_read_frame(ctypes.byref(cfg), ctypes.byref(mock), ctypes.byref(out)) == 0
    assert out.mic_q15 == 0
    assert out.current_amps_q16 == 0


def test_self_health_detects_stuck_saturated_noisy_and_cross_sensor_in_c_and_python(hal_and_sh_lib):
    sh_cfg_c = SHConfigC()
    hal_and_sh_lib.sh_default_config(ctypes.byref(sh_cfg_c))
    res_c = SHResultC()

    # 1. Stuck sensor
    stuck_g = np.zeros(512)
    assert check_sensor_health(stuck_g).status == "SENSOR_FAULT"
    stuck_q15 = (ctypes.c_int16 * 512)(*([0] * 512))
    hal_and_sh_lib.sh_check_q15(ctypes.byref(sh_cfg_c), stuck_q15, 512, 40 << 16, 0, 0, ctypes.byref(res_c))
    assert res_c.status == 1 and (res_c.flags & 1)

    # 2. Saturated sensor
    sat_g = np.full(512, 8.0)
    sat_g[0] = 0.0
    assert "SATURATED" in check_sensor_health(sat_g, config=SelfHealthConfig(full_scale_g=8.0)).reasons
    sat_q15 = (ctypes.c_int16 * 512)(*([32767] * 512))
    sat_q15[0] = 0
    hal_and_sh_lib.sh_check_q15(ctypes.byref(sh_cfg_c), sat_q15, 512, 40 << 16, 0, 0, ctypes.byref(res_c))
    assert res_c.status == 1 and (res_c.flags & 2)

    # 3. Excessively noisy sensor
    rng = np.random.default_rng(1)
    noisy_g = rng.choice([-6.0, 6.0], size=512)
    assert "EXCESS_NOISE" in check_sensor_health(noisy_g).reasons

    # 4. Cross-sensor current mismatch (motor running at 4 A, accel dead)
    dead_g = rng.normal(0.0, 0.0005, size=512)
    sh_cross = check_sensor_health(dead_g, motor_current_amps=4.0)
    assert sh_cross.status == "SENSOR_FAULT"
    assert "CROSS_SENSOR_CURRENT_MISMATCH" in sh_cross.reasons
