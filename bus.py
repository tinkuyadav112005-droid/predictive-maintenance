"""Message transport: Kafka in deployment, an in-process queue for local runs and tests."""
from __future__ import annotations

import json
import queue

from .config import Settings


class MemoryBus:
    def __init__(self, maxsize: int = 10_000):
        self.queue: queue.Queue = queue.Queue(maxsize=maxsize)

    def publish(self, messages: list[dict]) -> None:
        for message in messages:
            self.queue.put(message)          # blocks when full (backpressure)

    def poll(self, max_messages: int = 500, timeout: float = 0.5) -> list[dict]:
        try:
            batch = [self.queue.get(timeout=timeout)]
        except queue.Empty:
            return []
        while len(batch) < max_messages:
            try:
                batch.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return batch


def _decode(raw: bytes):
    """Return None for undecodable payloads so one bad message cannot stall the consumer."""
    try:
        return json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


class KafkaBus:
    def __init__(self, settings: Settings, role: str):
        from kafka import KafkaConsumer, KafkaProducer   # only needed in Kafka mode

        self.topic = settings.topic
        if role == "producer":
            self.producer = KafkaProducer(
                bootstrap_servers=settings.kafka_servers, linger_ms=20, acks="all",
                key_serializer=str.encode,
                value_serializer=lambda m: json.dumps(m).encode())
        else:
            self.consumer = KafkaConsumer(
                settings.topic, bootstrap_servers=settings.kafka_servers,
                group_id="failure-scorer", auto_offset_reset="latest",
                value_deserializer=_decode)

    def publish(self, messages: list[dict]) -> None:
        for message in messages:
            # Keying by machine keeps each machine's readings ordered in one partition.
            self.producer.send(self.topic, key=message["machine_id"], value=message)

    def poll(self, max_messages: int = 500, timeout: float = 0.5) -> list[dict]:
        records = self.consumer.poll(timeout_ms=int(timeout * 1000), max_records=max_messages)
        return [record.value for partition in records.values() for record in partition]
