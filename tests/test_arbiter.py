"""Unit and evaluation-matrix tests for CalibrationArbiter and calibration freeze."""

import numpy as np

from tinyml.arbiter import CalibrationArbiter
from tinyml.arbiter_eval import run_evaluation_matrix


def test_arbiter_freezes_on_fault_and_unfreezes():
    fs = 10000.0
    t = np.arange(0, 0.5, 1.0 / fs)
    # Healthy 30 Hz nominal signal
    healthy = 0.45 * np.sin(2.0 * np.pi * 30.0 * t)
    axes_healthy = np.stack([healthy, 0.9 * healthy, 0.45 * healthy], axis=0)

    arb = CalibrationArbiter(baseline_rms_g=0.32)
    ev_norm = arb.step(axes_healthy, mean_temp_c=45.0)
    assert ev_norm.decision == "normal"
    assert ev_norm.calibration_frozen is False

    # Inject localized 2.8 kHz bearing resonance impulses on radial X/Y (anisotropic)
    impulses = np.zeros_like(t)
    impulses[::100] = 2.5
    res_kernel = np.exp(-200.0 * t[:200]) * np.sin(2.0 * np.pi * 2800.0 * t[:200])
    fault_sig = np.convolve(impulses, res_kernel, mode="full")[: len(t)]
    axes_fault = np.stack([healthy + fault_sig, 0.9 * healthy + 0.7 * fault_sig, 0.45 * healthy], axis=0)

    ev_fault = arb.step(axes_fault, mean_temp_c=45.0)
    assert ev_fault.decision == "fault"
    assert ev_fault.calibration_frozen is True
    assert ev_fault.spectral_localisation > 1.0

    # Manual unfreeze clears latch
    arb.unfreeze()
    assert arb.calibration_frozen is False


def test_arbiter_temp_correlation_and_uniformity_on_drift():
    fs = 10000.0
    t = np.arange(0, 0.5, 1.0 / fs)
    base = 0.45 * np.sin(2.0 * np.pi * 30.0 * t)

    arb = CalibrationArbiter(baseline_rms_g=0.32)
    last_ev = None
    for step_idx in range(6):
        temp_c = 30.0 + 8.0 * step_idx
        dc_offset = 0.015 * (temp_c - 25.0)
        axes = np.stack([base + dc_offset, 0.9 * base + dc_offset, 0.45 * base + dc_offset], axis=0)
        last_ev = arb.step(axes, mean_temp_c=temp_c)

    assert last_ev is not None
    assert last_ev.decision == "drift"
    assert last_ev.calibration_frozen is False
    assert last_ev.temp_correlation > 0.95
    assert last_ev.cross_axis_uniformity > 0.65


def test_evaluation_matrix_confusion_and_freeze_rates():
    cm, metrics = run_evaluation_matrix(seed=42)
    assert cm.shape == (3, 3)
    by_name = {m.scenario: m for m in metrics}

    assert by_name["drift_only"].pred_counts["drift"] == by_name["drift_only"].n_windows
    assert by_name["drift_only"].freeze_rate_pct == 0.0

    assert by_name["fault_only"].pred_counts["fault"] == by_name["fault_only"].n_windows
    assert by_name["fault_only"].freeze_rate_pct == 100.0

    assert by_name["drift_plus_fault"].pred_counts["fault"] == by_name["drift_plus_fault"].n_windows
    assert by_name["drift_plus_fault"].freeze_rate_pct == 100.0
