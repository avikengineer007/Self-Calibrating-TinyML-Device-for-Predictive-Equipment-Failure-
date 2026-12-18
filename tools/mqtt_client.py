"""TLS MQTT telemetry & alert publisher with environment-only secret configuration."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import ssl
from typing import Any

from ml.pipeline import PipelineDecision


@dataclass(frozen=True)
class TLSMQTTConfig:
    """MQTT over TLS configuration loaded strictly from environment variables."""

    broker_host: str
    broker_port: int
    ca_cert_path: str | None
    username: str | None
    password: str | None
    topic_prefix: str = "tinyml/predictive-maintenance"

    @classmethod
    def from_env(cls) -> "TLSMQTTConfig":
        host = os.environ.get("MQTT_BROKER", "").strip()
        if not host:
            raise ValueError("MQTT_BROKER environment variable must be set (no hard-coded broker/secrets).")
        port = int(os.environ.get("MQTT_PORT", "8883"))
        return cls(
            broker_host=host,
            broker_port=port,
            ca_cert_path=os.environ.get("MQTT_CA_CERT"),
            username=os.environ.get("MQTT_USERNAME"),
            password=os.environ.get("MQTT_PASSWORD"),
            topic_prefix=os.environ.get("MQTT_TOPIC_PREFIX", "tinyml/predictive-maintenance"),
        )


def build_tls_context(ca_cert_path: str | None = None) -> ssl.SSLContext:
    """Create a strict TLS >= 1.2 client SSLContext with certificate verification."""
    ctx = ssl.create_default_context(
        purpose=ssl.Purpose.SERVER_AUTH,
        cafile=ca_cert_path if ca_cert_path else None,
    )
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def format_telemetry_payload(decision: PipelineDecision, device_id: str = "edge-node-01") -> dict[str, Any]:
    """Build an explainable telemetry/alert JSON payload from a PipelineDecision."""
    is_alert = decision.status in ("EQUIPMENT_FAULT", "SENSOR_FAULT")
    return {
        "device_id": device_id,
        "window_idx": decision.window_idx,
        "status": decision.status,
        "alert": is_alert,
        "mode": decision.mode,
        "health_index": round(decision.health_index, 2),
        "rul_windows": round(decision.rul_windows, 1) if decision.rul_windows is not None else None,
        "dominant_band": decision.dominant_band,
        "tier1_score": round(decision.tier1_score, 4),
        "tier2_woken": decision.tier2_woken,
        "tier2_score": round(decision.tier2_score, 4) if decision.tier2_score is not None else None,
        "calibration_frozen": decision.calibration_frozen,
        "calibration_updated": decision.calibration_updated,
        "reasons": list(decision.reasons),
    }


class MQTTTelemetryPublisher:
    """Publishes telemetry & alerts over TLS, with dry-run recording for host simulation."""

    def __init__(self, config: TLSMQTTConfig, device_id: str = "edge-node-01", dry_run: bool = True) -> None:
        self.config = config
        self.device_id = device_id
        self.dry_run = dry_run
        self.ssl_context = build_tls_context(config.ca_cert_path)
        self.published_messages: list[tuple[str, str]] = []

    def publish_decision(self, decision: PipelineDecision) -> tuple[str, str]:
        payload = format_telemetry_payload(decision, device_id=self.device_id)
        subtopic = "alerts" if payload["alert"] else "telemetry"
        topic = f"{self.config.topic_prefix}/{self.device_id}/{subtopic}"
        encoded = json.dumps(payload)
        self.published_messages.append((topic, encoded))
        return topic, encoded
