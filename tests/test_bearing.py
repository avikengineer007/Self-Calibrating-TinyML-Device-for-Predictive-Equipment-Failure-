"""Unit tests for bearing geometry, defect frequencies, and fault synthesis."""

import numpy as np
import pytest
from scipy.signal import hilbert

from sim.bearing import (
    BearingGeometry,
    compute_defect_frequencies,
    synthesize_bearing_fault,
)


def test_defect_frequencies_skf6205():
    geom = BearingGeometry(n_balls=9, ball_diameter_mm=7.94, pitch_diameter_mm=39.04, contact_angle_deg=0.0)
    shaft_hz = 30.0  # 1800 RPM
    freqs = compute_defect_frequencies(shaft_hz, geom)

    ratio = 7.94 / 39.04
    expected_ftf = 0.5 * shaft_hz * (1.0 - ratio)
    expected_bpfo = 4.5 * shaft_hz * (1.0 - ratio)
    expected_bpfi = 4.5 * shaft_hz * (1.0 + ratio)
    expected_bsf = (39.04 / (2.0 * 7.94)) * shaft_hz * (1.0 - ratio**2)

    assert freqs.ftf == pytest.approx(expected_ftf, rel=1e-6)
    assert freqs.bpfo == pytest.approx(expected_bpfo, rel=1e-6)
    assert freqs.bpfi == pytest.approx(expected_bpfi, rel=1e-6)
    assert freqs.bsf == pytest.approx(expected_bsf, rel=1e-6)
    assert freqs.bpfo < freqs.bpfi
    assert freqs.ftf < shaft_hz


def test_bearing_invalid_inputs():
    with pytest.raises(ValueError):
        BearingGeometry(n_balls=0)
    with pytest.raises(ValueError):
        BearingGeometry(ball_diameter_mm=40.0, pitch_diameter_mm=30.0)
    with pytest.raises(ValueError):
        compute_defect_frequencies(0.0)

    t = np.linspace(0, 1, 1000)
    with pytest.raises(ValueError):
        synthesize_bearing_fault(t, 30.0, fault_type="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        synthesize_bearing_fault(t, 30.0, fault_type="outer_race", severity=-0.5)


def test_healthy_returns_zeros():
    t = np.linspace(0, 1, 2000)
    sig = synthesize_bearing_fault(t, 30.0, fault_type="healthy", severity=1.0)
    assert np.all(sig == 0.0)
    sig_zero = synthesize_bearing_fault(t, 30.0, fault_type="outer_race", severity=0.0)
    assert np.all(sig_zero == 0.0)


@pytest.mark.parametrize(
    ("fault_type", "attr_name"),
    [
        ("outer_race", "bpfo"),
        ("inner_race", "bpfi"),
        ("ball", "bsf"),
    ],
)
def test_fault_envelope_spectrum_peaks_at_defect_frequency(fault_type, attr_name):
    fs = 10000.0
    t = np.arange(0, 2.0, 1.0 / fs)
    shaft_hz = 30.0
    geom = BearingGeometry()
    freqs_obj = compute_defect_frequencies(shaft_hz, geom)
    target_hz = getattr(freqs_obj, attr_name)

    sig = synthesize_bearing_fault(
        t,
        shaft_hz=shaft_hz,
        fault_type=fault_type,
        severity=1.2,
        geometry=geom,
        slip_jitter=0.005,
        rng=np.random.default_rng(123),
    )

    envelope = np.abs(hilbert(sig))
    envelope -= np.mean(envelope)
    fft_freqs = np.fft.rfftfreq(len(t), d=1.0 / fs)
    fft_mag = np.abs(np.fft.rfft(envelope))

    # Peak in a +-3 Hz band around theoretical defect frequency should exceed median background
    band = (fft_freqs >= target_hz - 3.0) & (fft_freqs <= target_hz + 3.0)
    bg = (fft_freqs >= 10.0) & (fft_freqs <= 250.0) & (~band)
    assert np.max(fft_mag[band]) > 4.0 * np.median(fft_mag[bg])


def test_fault_severity_scales_rms():
    t = np.arange(0, 1.0, 1.0 / 10000.0)
    low = synthesize_bearing_fault(t, 30.0, "outer_race", severity=0.5, rng=np.random.default_rng(1))
    high = synthesize_bearing_fault(t, 30.0, "outer_race", severity=1.5, rng=np.random.default_rng(1))
    rms_low = np.sqrt(np.mean(low**2))
    rms_high = np.sqrt(np.mean(high**2))
    assert rms_high > 2.5 * rms_low
