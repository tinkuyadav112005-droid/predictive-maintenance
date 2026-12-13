"""Publish simulated sensor readings to the bus.

Usage: python -m pdm.producer
"""
from __future__ import annotations

import logging
import time

from .bus import KafkaBus
from .config import Settings
from .simulator import live_messages

log = logging.getLogger(__name__)


def produce(bus, settings: Settings) -> None:
    for batch in live_messages(settings.machines):
        bus.publish(batch)
        time.sleep(settings.interval_s)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings()
    while True:
        try:
            log.info("Publishing to Kafka topic %s", settings.topic)
            produce(KafkaBus(settings, "producer"), settings)
        except Exception:
            log.exception("Producer failed; retrying in 5 s")
            time.sleep(5)


if __name__ == "__main__":
    main()
