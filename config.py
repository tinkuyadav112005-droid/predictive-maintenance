"""Central configuration. Every runtime setting can be overridden by an env var."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

SENSORS = (
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rpm",
    "motor_current_a",
    "oil_quality_pct",
)

SAMPLE_MINUTES = 10                          # machine time between two readings
WINDOW = 36                                  # feature window: 6 hours of readings
HORIZON = 24 * 60 // SAMPLE_MINUTES          # label horizon: 24 hours of readings


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    bus: str = _env("PDM_BUS", "memory")                 # "memory" or "kafka"
    kafka_servers: str = _env("KAFKA_SERVERS", "localhost:9092")
    topic: str = _env("KAFKA_TOPIC", "sensor-readings")
    model_path: str = _env("MODEL_PATH", "artifacts/model.joblib")
    machines: int = field(default_factory=lambda: int(os.getenv("MACHINES", "6")))
    interval_s: float = field(default_factory=lambda: float(os.getenv("INTERVAL_S", "0.5")))
    threshold: float = field(default_factory=lambda: float(os.getenv("ALERT_THRESHOLD", "0.7")))
    webhook_url: str = _env("WEBHOOK_URL", "")
    smtp_host: str = _env("SMTP_HOST", "")
    smtp_port: int = field(default_factory=lambda: int(os.getenv("SMTP_PORT", "587")))
    smtp_user: str = _env("SMTP_USER", "")
    smtp_password: str = _env("SMTP_PASSWORD", "")
    alert_email_to: str = _env("ALERT_EMAIL_TO", "")
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))
