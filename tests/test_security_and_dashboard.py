"""Tests for Stage 5 (Ed25519 Signing & TLS MQTT) and Stage 6 (HTML Dashboard)."""

from pathlib import Path
import ssl

import pytest

from ml.pipeline import PipelineDecision
from tools.dashboard import render_dashboard
from tools.mqtt_client import MQTTTelemetryPublisher, TLSMQTTConfig
from tools.security import generate_keypair, sign_blob, verify_blob


def test_ed25519_blob_signing_and_tamper_rejection(tmp_path: Path):
    priv_p, pub_p = generate_keypair(tmp_path / "dev_priv.pem", tmp_path / "dev_pub.pem")
    blob_p = tmp_path / "ae_int8.tflite"
    blob_p.write_bytes(b"TFL3_TEST_MODEL_PAYLOAD_BYTES")

    manifest_p = tmp_path / "ae_int8.manifest.json"
    sign_blob(blob_p, priv_p, manifest_path=manifest_p)
    assert verify_blob(blob_p, pub_p, manifest_p) is True

    # Tamper 1 byte -> verification must fail
    blob_p.write_bytes(b"TFL3_TEST_MODEL_PAYLOAD_BYTEZ")
    assert verify_blob(blob_p, pub_p, manifest_p) is False


def test_tls_mqtt_env_only_secrets_and_alert_payload(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MQTT_BROKER", raising=False)
    with pytest.raises(ValueError):
        TLSMQTTConfig.from_env()

    monkeypatch.setenv("MQTT_BROKER", "mqtt.example.local")
    monkeypatch.setenv("MQTT_PORT", "8883")
    monkeypatch.setenv("MQTT_USERNAME", "edge-device")
    monkeypatch.setenv("MQTT_PASSWORD", "ephemeral-token")

    cfg = TLSMQTTConfig.from_env()
    pub = MQTTTelemetryPublisher(cfg, device_id="pump-01", dry_run=True)
    assert pub.ssl_context.minimum_version == ssl.TLSVersion.TLSv1_2
    assert pub.ssl_context.verify_mode == ssl.CERT_REQUIRED

    dec = PipelineDecision(
        window_idx=12,
        status="EQUIPMENT_FAULT",
        mode="nominal",
        tier1_score=4.5,
        tier2_woken=True,
        tier2_score=1.8,
        health_index=42.5,
        rul_windows=18.0,
        calibration_frozen=True,
        calibration_updated=False,
        reasons=("FAULT_DETECTED(loc=1.40,kurt=4.20,uni=0.15)",),
        dominant_band="1000-3500Hz",
    )
    topic, payload_json = pub.publish_decision(dec)
    assert topic.endswith("/pump-01/alerts")
    assert "1000-3500Hz" in payload_json
    assert "EQUIPMENT_FAULT" in payload_json


def test_minimal_dashboard_generation(tmp_path: Path):
    decisions = [
        PipelineDecision(0, "NORMAL", "idle", 0.4, False, None, 99.0, None, False, False, ("WITHIN_NORMAL_BASELINE",), "5-200Hz"),
        PipelineDecision(1, "DRIFT_CALIBRATED", "nominal", 0.9, False, None, 97.5, None, False, True, ("DRIFT_COMPENSATED",), "5-200Hz"),
        PipelineDecision(2, "EQUIPMENT_FAULT", "nominal", 5.2, True, 2.1, 41.0, 12.5, True, False, ("FAULT_DETECTED",), "1000-3500Hz"),
    ]
    out_html = render_dashboard(decisions, tmp_path / "dashboard.html")
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert "Self-Calibrating TinyML Edge Telemetry" in content
    assert "EQUIPMENT_FAULT" in content
    assert "1000-3500Hz" in content
