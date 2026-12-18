"""Unit tests for rotating machine operating modes and baseline vibration."""

import numpy as np
import pytest

from sim.machine import OPERATING_MODES, get_operating_mode, synthesize_machine_vibration


def test_operating_modes_ordering():
    specs = [get_operating_mode(m) for m in OPERATING_MODES]
    assert [s.name for s in specs] == ["idle", "nominal", "heavy_load"]
    assert specs[0].rpm < specs[1].rpm < specs[2].rpm
    assert specs[0].load_factor < specs[1].load_factor < specs[2].load_factor


def test_unknown_operating_mode_raises():
    with pytest.raises(ValueError):
        get_operating_mode("turbo")  # type: ignore[arg-type]


def test_baseline_fft_peak_matches_shaft_frequency():
    fs = 5000.0
    t = np.arange(0, 2.0, 1.0 / fs)
    for mode in OPERATING_MODES:
        spec = get_operating_mode(mode)
        sig = synthesize_machine_vibration(t, mode=mode, speed_jitter_std=0.0, rng=np.random.default_rng(10))
        freqs = np.fft.rfftfreq(len(t), d=1.0 / fs)
        mag = np.abs(np.fft.rfft(sig))
        peak_hz = freqs[int(np.argmax(mag))]
        assert peak_hz == pytest.approx(spec.shaft_hz, abs=1.0)


def test_baseline_rms_increases_with_load_and_is_deterministic():
    fs = 5000.0
    t = np.arange(0, 1.0, 1.0 / fs)
    rms_vals = []
    for mode in OPERATING_MODES:
        sig1 = synthesize_machine_vibration(t, mode=mode, rng=np.random.default_rng(42))
        sig2 = synthesize_machine_vibration(t, mode=mode, rng=np.random.default_rng(42))
        np.testing.assert_allclose(sig1, sig2)
        rms_vals.append(float(np.sqrt(np.mean(sig1**2))))

    assert rms_vals[0] < rms_vals[1] < rms_vals[2]
