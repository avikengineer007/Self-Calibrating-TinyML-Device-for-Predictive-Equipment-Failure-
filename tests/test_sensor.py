"""Unit tests for injectable sensor drift models and noise."""

import numpy as np
import pytest

from sim.sensor import DriftConfig, apply_sensor_model, generate_temperature_profile


def test_drift_config_has_drift_flag():
    assert not DriftConfig().has_drift()
    assert DriftConfig(bias_walk_std=0.01).has_drift()
    assert DriftConfig(scale_initial=0.9).has_drift()
    assert DriftConfig(temp_coeff_offset=0.005).has_drift()


def test_bias_linear_and_random_walk():
    fs = 1000.0
    t = np.arange(0, 2.0, 1.0 / fs)
    clean = np.zeros_like(t)
    temp = np.full_like(t, 25.0)
    cfg = DriftConfig(bias_walk_std=0.05, bias_linear_rate=0.5, noise_std=0.0)

    sensor, comp = apply_sensor_model(clean, t, temp, cfg, rng=np.random.default_rng(9))
    assert comp["bias_walk"][-1] > 0.5
    np.testing.assert_allclose(sensor, comp["bias_walk"])


def test_scale_change_and_step():
    t = np.linspace(0, 1.0, 1000)
    clean = np.ones_like(t)
    temp = np.full_like(t, 25.0)
    cfg = DriftConfig(
        scale_initial=1.2,
        scale_drift_rate=-0.2,
        scale_step_factor=0.5,
        scale_step_frac=0.5,
        noise_std=0.0,
    )
    sensor, comp = apply_sensor_model(clean, t, temp, cfg, rng=np.random.default_rng(1))
    assert sensor[0] == pytest.approx(1.2, abs=1e-6)
    assert sensor[499] < 1.2
    assert sensor[500] == pytest.approx(0.5 * (1.2 - 0.2 * t[500]), abs=1e-4)
    np.testing.assert_allclose(sensor, comp["gain"])


def test_temperature_coefficient_offset_and_scale():
    t = np.linspace(0, 1.0, 500)
    clean = np.full_like(t, 2.0)
    temp = np.full_like(t, 45.0)  # +20 degC above 25 degC ref
    cfg = DriftConfig(temp_coeff_offset=0.01, temp_coeff_scale=-0.005, temp_ref_c=25.0, noise_std=0.0)

    sensor, comp = apply_sensor_model(clean, t, temp, cfg)
    expected_gain = 1.0 + (-0.005) * 20.0  # 0.9
    expected_offset = 0.01 * 20.0          # 0.2
    np.testing.assert_allclose(comp["gain"], expected_gain)
    np.testing.assert_allclose(comp["temp_offset"], expected_offset)
    np.testing.assert_allclose(sensor, expected_gain * 2.0 + expected_offset)


def test_noise_std_matches_config():
    t = np.linspace(0, 2.0, 20000)
    clean = np.zeros_like(t)
    temp = np.full_like(t, 25.0)
    cfg = DriftConfig(noise_std=0.04)
    sensor, comp = apply_sensor_model(clean, t, temp, cfg, rng=np.random.default_rng(77))
    assert np.std(sensor) == pytest.approx(0.04, rel=0.05)
    np.testing.assert_allclose(sensor, comp["noise"])


def test_temperature_profile_warms_up():
    t = np.linspace(0, 5.0, 500)
    temp = generate_temperature_profile(t, base_temp_c=40.0, temp_rise_c=15.0, ripple_amp_c=0.0)
    assert temp[0] == pytest.approx(40.0, abs=1e-6)
    assert temp[-1] > 50.0
