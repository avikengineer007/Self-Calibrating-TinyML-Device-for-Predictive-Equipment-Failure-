"""Unit and integration tests for Python & C calibration modules."""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from sim.dataset import DRIFT_PROFILES
from tinyml.calibration import (
    CalibrationConfig,
    CalibrationState,
    evaluate_calibration_on_twin,
    fit_thermal_regression,
    idle_gravity_check,
    online_calibration_update,
)

FIRMWARE_DIR = Path(__file__).resolve().parent.parent / "firmware"
Q16 = 65536.0


class CalConfigC(ctypes.Structure):
    _fields_ = [
        ("temp_ref_c_q16", ctypes.c_int32),
        ("gravity_ref_g_q16", ctypes.c_int32),
        ("idle_max_ac_rms_q16", ctypes.c_int32),
        ("gravity_tol_q16", ctypes.c_int32),
        ("lr_bias_q16", ctypes.c_int32),
        ("lr_scale_q16", ctypes.c_int32),
        ("max_bias_step_q16", ctypes.c_int32),
        ("max_scale_step_q16", ctypes.c_int32),
        ("min_scale_q16", ctypes.c_int32),
        ("max_scale_q16", ctypes.c_int32),
        ("max_abs_bias_q16", ctypes.c_int32),
    ]


class CalStateC(ctypes.Structure):
    _fields_ = [
        ("bias_0_q16", ctypes.c_int32),
        ("bias_temp_coeff_q16", ctypes.c_int32),
        ("scale_0_q16", ctypes.c_int32),
        ("scale_temp_coeff_q16", ctypes.c_int32),
        ("temp_ref_c_q16", ctypes.c_int32),
        ("updates_applied", ctypes.c_int32),
    ]


class CalRegAccumC(ctypes.Structure):
    _fields_ = [
        ("count", ctypes.c_int32),
        ("temp_ref_c_q16", ctypes.c_int32),
        ("sum_x_q16", ctypes.c_int64),
        ("sum_x2_q32", ctypes.c_int64),
        ("sum_yb_q16", ctypes.c_int64),
        ("sum_xyb_q32", ctypes.c_int64),
        ("sum_ys_q16", ctypes.c_int64),
        ("sum_xys_q32", ctypes.c_int64),
    ]


class CalGravityResultC(ctypes.Structure):
    _fields_ = [
        ("is_idle", ctypes.c_int32),
        ("gravity_ok", ctypes.c_int32),
        ("ac_rms_q16", ctypes.c_int32),
        ("dc_mean_q16", ctypes.c_int32),
        ("dc_error_q16", ctypes.c_int32),
    ]


@pytest.fixture(scope="module")
def c_cal_lib(tmp_path_factory: pytest.TempPathFactory):
    build_dir = tmp_path_factory.mktemp("cal_c_build")
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_path = build_dir / f"calibration{ext}"
    c_src = FIRMWARE_DIR / "calibration.c"

    if shutil.which("gcc"):
        cmd = ["gcc", "-shared", "-O2", "-fPIC", str(c_src), "-o", str(lib_path)]
    elif shutil.which("clang"):
        cmd = ["clang", "-shared", "-O2", "-fPIC", str(c_src), "-o", str(lib_path)]
    else:
        cmd = [sys.executable, "-m", "ziglang", "cc", "-shared", "-O2", str(c_src), "-o", str(lib_path)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        pytest.fail(f"Failed to compile C calibration module:\n{proc.stderr}")

    lib = ctypes.CDLL(str(lib_path))
    lib.cal_ram_usage_bytes.restype = ctypes.c_uint32
    lib.cal_default_config.argtypes = [ctypes.POINTER(CalConfigC)]
    lib.cal_init.argtypes = [ctypes.POINTER(CalStateC), ctypes.POINTER(CalConfigC)]
    lib.cal_reg_reset.argtypes = [ctypes.POINTER(CalRegAccumC), ctypes.c_int32]
    lib.cal_reg_add.argtypes = [ctypes.POINTER(CalRegAccumC), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.cal_reg_solve.argtypes = [ctypes.POINTER(CalRegAccumC), ctypes.POINTER(CalConfigC), ctypes.POINTER(CalStateC)]
    lib.cal_reg_solve.restype = ctypes.c_int32
    lib.cal_apply_q16.argtypes = [
        ctypes.POINTER(CalStateC),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cal_idle_gravity_check.argtypes = [
        ctypes.POINTER(CalStateC),
        ctypes.POINTER(CalConfigC),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(CalGravityResultC),
    ]
    lib.cal_online_update.argtypes = [
        ctypes.POINTER(CalStateC),
        ctypes.POINTER(CalConfigC),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(CalGravityResultC),
    ]
    return lib


def test_c_calibration_ram_budget_under_32kb(c_cal_lib):
    ram_bytes = c_cal_lib.cal_ram_usage_bytes()
    assert 0 < ram_bytes < 32768


def test_thermal_regression_recovers_coefficients():
    temps = np.array([25.0, 40.0, 55.0, 70.0, 85.0])
    biases = 0.05 + 0.012 * (temps - 25.0)
    scales = 1.02 - 0.004 * (temps - 25.0)

    state = fit_thermal_regression(temps, biases, scales)
    assert state.bias_0_g == pytest.approx(0.05, abs=1e-6)
    assert state.bias_temp_coeff == pytest.approx(0.012, abs=1e-6)
    assert state.scale_0 == pytest.approx(1.02, abs=1e-6)
    assert state.scale_temp_coeff == pytest.approx(-0.004, abs=1e-6)


def test_idle_gravity_check_and_bounded_online_update():
    cfg = CalibrationConfig(max_bias_step_g=0.05, max_scale_step=0.03)
    state = CalibrationState()

    # Large bias offset (+0.8 g) in idle state -> step must be bounded by 0.05 g
    t = np.linspace(0, 0.5, 500)
    idle_sig = 0.8 + 0.1 * np.sin(2 * np.pi * 15.0 * t)
    next_state, grav = online_calibration_update(state, idle_sig, temp_c=25.0, ref_ac_rms_g=0.0707, config=cfg)

    assert grav.is_idle is True
    assert grav.gravity_ok is False
    assert abs(next_state.bias_0_g - state.bias_0_g) == pytest.approx(0.05, abs=1e-6)
    assert abs(next_state.scale_0 - state.scale_0) <= 0.03 + 1e-6

    # High-AC non-idle signal -> bias update should be gated off
    high_ac_sig = 0.8 + 1.0 * np.sin(2 * np.pi * 45.0 * t)
    gated_state, grav_high = online_calibration_update(state, high_ac_sig, temp_c=25.0, config=cfg)
    assert grav_high.is_idle is False
    assert gated_state.bias_0_g == 0.0


@pytest.mark.parametrize("profile_name", ["temp_coeff", "scale_change", "combined"])
def test_twin_evaluation_reduces_residual_error(profile_name):
    rep = evaluate_calibration_on_twin(DRIFT_PROFILES[profile_name], profile_name=profile_name, seed=42)
    assert rep.waveform_rmse_after_g < rep.waveform_rmse_before_g
    assert rep.rms_rel_err_after_pct < rep.rms_rel_err_before_pct


def test_python_and_c_calibration_match_within_tolerance(c_cal_lib):
    temps = np.array([25.0, 40.0, 60.0, 80.0])
    biases = 0.04 + 0.011 * (temps - 25.0)
    scales = 0.96 - 0.003 * (temps - 25.0)

    py_state = fit_thermal_regression(temps, biases, scales)

    cfg_c = CalConfigC()
    c_cal_lib.cal_default_config(ctypes.byref(cfg_c))
    acc_c = CalRegAccumC()
    c_cal_lib.cal_reg_reset(ctypes.byref(acc_c), int(round(25.0 * Q16)))
    for tc, b, s in zip(temps, biases, scales):
        c_cal_lib.cal_reg_add(ctypes.byref(acc_c), int(round(tc * Q16)), int(round(b * Q16)), int(round(s * Q16)))

    state_c = CalStateC()
    rc = c_cal_lib.cal_reg_solve(ctypes.byref(acc_c), ctypes.byref(cfg_c), ctypes.byref(state_c))
    assert rc == 0

    assert state_c.bias_0_q16 / Q16 == pytest.approx(py_state.bias_0_g, abs=2e-3)
    assert state_c.bias_temp_coeff_q16 / Q16 == pytest.approx(py_state.bias_temp_coeff, abs=2e-4)
    assert state_c.scale_0_q16 / Q16 == pytest.approx(py_state.scale_0, abs=2e-3)
    assert state_c.scale_temp_coeff_q16 / Q16 == pytest.approx(py_state.scale_temp_coeff, abs=2e-4)

    # Compare online update and calibrated output on an idle window at 55 degC
    rng = np.random.default_rng(7)
    raw = 0.45 + 0.12 * np.sin(2 * np.pi * 15.0 * np.linspace(0, 0.5, 2000)) + rng.normal(0, 0.01, 2000)
    mean_temp = 55.0

    py_next, py_grav = online_calibration_update(py_state, raw, temp_c=mean_temp, ref_ac_rms_g=0.085)
    py_out = py_next.apply(raw, mean_temp)

    raw_q16 = (ctypes.c_int32 * len(raw))(*np.round(raw * Q16).astype(np.int32).tolist())
    out_q16 = (ctypes.c_int32 * len(raw))()
    grav_c = CalGravityResultC()

    c_cal_lib.cal_online_update(
        ctypes.byref(state_c),
        ctypes.byref(cfg_c),
        raw_q16,
        int(round(mean_temp * Q16)),
        len(raw),
        int(round(0.085 * Q16)),
        ctypes.byref(grav_c),
    )
    c_cal_lib.cal_apply_q16(ctypes.byref(state_c), raw_q16, int(round(mean_temp * Q16)), len(raw), out_q16)

    assert bool(grav_c.is_idle) == py_grav.is_idle
    assert state_c.bias_0_q16 / Q16 == pytest.approx(py_next.bias_0_g, abs=3e-3)
    assert state_c.scale_0_q16 / Q16 == pytest.approx(py_next.scale_0, abs=3e-3)

    c_out = np.array([out_q16[i] / Q16 for i in range(len(raw))])
    np.testing.assert_allclose(c_out, py_out, atol=5e-3)
