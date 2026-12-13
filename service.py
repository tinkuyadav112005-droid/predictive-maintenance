"""Scoring service: consumes readings, raises alerts and serves the dashboard.

Usage: python -m pdm.service
"""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque

import uvicorn
from flask import Flask, abort, jsonify

from .alerting import AlertRule, Notifier
from .bus import KafkaBus, MemoryBus
from .config import SENSORS, Settings
from .producer import produce
from .scoring import Scorer

log = logging.getLogger(__name__)

HISTORY = 288          # 48 hours of machine time per machine
STALE_AFTER_S = 30


class Pipeline:
    """Connects scorer, alert rule and notifier, and holds what the dashboard shows."""

    def __init__(self, scorer: Scorer, rule: AlertRule, notifier: Notifier):
        self.scorer, self.rule, self.notifier = scorer, rule, notifier
        self.lock = threading.Lock()
        self.latest: dict[str, dict] = {}
        self.history = defaultdict(lambda: deque(maxlen=HISTORY))
        self.alerts: deque = deque(maxlen=50)
        self.last_message = 0.0

    def handle(self, messages: list[dict]) -> None:
        with self.lock:
            for result in self.scorer.process(messages):
                machine = result["machine_id"]
                self.latest[machine] = result
                self.history[machine].append(
                    {"probability": result["probability"], **result["readings"]})
                alert = self.rule.update(result)
                result["alert"] = machine in self.rule.active
                if alert:
                    alert["delivery"] = "pending"
                    self.alerts.appendleft(alert)
                    self.notifier.send(alert)
            if messages:
                self.last_message = time.monotonic()

    def consume(self, make_bus) -> None:
        """Run forever, reconnecting if the broker is unavailable."""
        bus = None
        while True:
            try:
                bus = bus or make_bus()
                self.handle(bus.poll())
            except Exception:
                log.exception("Consumer error; retrying in 5 s")
                bus = None
                time.sleep(5)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "threshold": self.rule.threshold,
                "sensors": list(SENSORS),
                "machines": [self.latest[m] for m in sorted(self.latest)],
                "alerts": [{k: v for k, v in a.items() if k != "readings"} for a in self.alerts],
                "stats": dict(self.scorer.stats),
                "healthy": self.is_healthy(),
            }

    def machine_history(self, machine_id: str) -> list[dict] | None:
        with self.lock:
            return list(self.history[machine_id]) if machine_id in self.history else None

    def is_healthy(self) -> bool:
        return time.monotonic() - self.last_message < STALE_AFTER_S


def create_app(pipeline: Pipeline) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/health")
    def health():
        ok = pipeline.is_healthy()
        return jsonify(status="ok" if ok else "no recent data"), 200 if ok else 503

    @app.get("/api/state")
    def state():
        return jsonify(pipeline.snapshot())

    @app.get("/api/machines/<machine_id>")
    def machine(machine_id: str):
        history = pipeline.machine_history(machine_id)
        if history is None:
            abort(404)
        return jsonify(history)

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings()
    pipeline = Pipeline(
        Scorer(settings.model_path), AlertRule(settings.threshold), Notifier(settings))

    if settings.bus == "kafka":
        make_bus = lambda: KafkaBus(settings, "consumer")
    else:
        bus = MemoryBus()
        make_bus = lambda: bus
        threading.Thread(target=produce, args=(bus, settings), daemon=True).start()

    threading.Thread(target=pipeline.consume, args=(make_bus,), daemon=True).start()
    uvicorn.run(create_app(pipeline), host="0.0.0.0", port=settings.port,
                interface="wsgi", access_log=False)


if __name__ == "__main__":
    main()
