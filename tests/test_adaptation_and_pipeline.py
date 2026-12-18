"""Tests for Stage 3 (Adaptation/HI/RUL) and Stage 4 (Tiered Pipeline & Poisoning Defence)."""

import numpy as np

from ml.adaptation import AdaptiveHealthMonitor, detect_operating_mode
from ml.pipeline import EdgePipeline, PoisoningDefenceConfig
from sim.machine import OPERATING_MODES, get_operating_mode
from sim.twin import DigitalTwin
from tinyml.anomaly import INT8Autoencoder, Standardizer, StatisticalGate
from tinyml.arbiter import CalibrationArbiter
from tinyml.calibration import CalibrationState
from tinyml.features import FeatureConfig, extract_features


def test_operating_mode_detection_and_conformal_rul():
    twin = DigitalTwin(fs=10000.0)
    for mode in OPERATING_MODES:
        res = twin.simulate(duration_s=0.5, mode=mode, fault_type="healthy", seed=10)
        assert detect_operating_mode(res.clean_signal, fs=10000.0) == mode

    monitor = AdaptiveHealthMonitor(ewma_alpha=0.5, conformal_alpha=0.05)
    monitor.fit_mode_baseline("nominal", normal_rms=np.full(50, 0.35), normal_scores=np.linspace(0.5, 1.5, 50))

    # Simulate progressive degradation -> Health Index drops and RUL becomes finite, then 0 at failure
    statuses = [monitor.update("nominal", s) for s in [1.0, 1.2, 2.0, 2.6, 3.2, 6.0, 7.5]]
    assert statuses[0].health_index > 90.0
    assert statuses[4].rul_windows is not None and statuses[4].rul_windows > 0.0
    assert statuses[-1].health_index < 20.0
    assert statuses[-1].is_anomalous is True
    assert statuses[-1].rul_windows == 0.0


def test_tiered_pipeline_and_baseline_poisoning_defence():
    twin = DigitalTwin(fs=10000.0)
    feat_cfg = FeatureConfig(fs=10000.0, n_fft=4096, full_scale_g=8.0)

    # Fit scaler, Tier 1 gate, Tier 2 INT8 AE, and per-mode baselines on normal-only data
    train_feats = []
    monitor = AdaptiveHealthMonitor()
    rms_by_mode = {}
    for m_idx, mode in enumerate(OPERATING_MODES):
        mode_feats = []
        mode_rms = []
        for r in range(6):
            sim_res = twin.simulate(duration_s=0.5, mode=mode, fault_type="healthy", seed=100 * m_idx + r)
            f = extract_features(sim_res.sensor_signal[:4096], config=feat_cfg)
            mode_feats.append(f.to_vector())
            mode_rms.append(f.rms)
        train_feats.extend(mode_feats)
        rms_by_mode[mode] = mode_rms

    X_train_raw = np.stack(train_feats, axis=0)
    scaler = Standardizer.fit(X_train_raw)
    X_train = scaler.transform(X_train_raw)

    gate = StatisticalGate(reg_eps=1e-2, quantile=0.98).fit(X_train)
    ae = INT8Autoencoder(in_dim=13, epochs=60, seed=42).fit(X_train)

    for m_idx, mode in enumerate(OPERATING_MODES):
        sl = slice(m_idx * 6, (m_idx + 1) * 6)
        scores = gate.score_samples(X_train[sl])
        monitor.fit_mode_baseline(mode, np.array(rms_by_mode[mode]), scores)

    pipe = EdgePipeline(
        scaler=scaler,
        gate=gate,
        ae=ae,
        cal_state=CalibrationState(),
        arbiter=CalibrationArbiter(baseline_rms_g=float(np.mean(rms_by_mode["nominal"]))),
        health_monitor=monitor,
        poison_cfg=PoisoningDefenceConfig(max_cum_bias_drift_g=0.12, min_temp_corr_for_large_drift=0.6),
    )

    # 1. Normal window -> Tier 2 AE should NOT wake up
    norm_res = twin.simulate(duration_s=0.5, mode="nominal", fault_type="healthy", seed=999)
    d_norm = pipe.process_window(norm_res.sensor_signal[:4096], temp_c=48.0)
    assert d_norm.status == "NORMAL"
    assert d_norm.tier2_woken is False

    # 2. Sensor fault (stuck) -> SENSOR_FAULT, never healthy
    d_sf = pipe.process_window(np.zeros(4096), temp_c=48.0)
    assert d_sf.status == "SENSOR_FAULT"
    assert d_sf.calibration_frozen is True

    # 3. Slow-drift baseline-poisoning attack at constant temperature (no temp correlation)
    for step in range(10):
        poisoned = norm_res.sensor_signal[:4096] + (0.04 * (step + 1))
        d_atk = pipe.process_window(poisoned, temp_c=48.0)
    assert d_atk.calibration_frozen is True
    assert "BASELINE_POISONING_DEFENCE_FREEZE" in d_atk.reasons

    # 4. Equipment fault -> Tier 2 AE woken + calibration frozen
    fault_res = twin.simulate(duration_s=0.5, mode="nominal", fault_type="outer_race", fault_severity=1.2, seed=777)
    d_flt = pipe.process_window(fault_res.sensor_signal[:4096], temp_c=48.0)
    assert d_flt.status == "EQUIPMENT_FAULT"
    assert d_flt.tier2_woken is True
    assert d_flt.calibration_frozen is True
