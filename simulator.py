"""Synthetic sensor data for rotating equipment.

Each machine alternates between healthy operation and a degradation phase that
ends in failure, after which it is repaired. The same generator produces the
labelled history used for training and the live stream used for serving.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from .config import HORIZON, SAMPLE_MINUTES, SENSORS

BASELINE = np.array([65.0, 2.5, 6.0, 1480.0, 32.0, 92.0])
NOISE = np.array([1.2, 0.18, 0.12, 9.0, 0.7, 0.8])
LOAD_EFFECT = np.array([3.0, 0.25, 0.20, -12.0, 2.0, 0.0])   # daily load cycle

# Change in each sensor when the fault is fully developed.
FAILURE_MODES = {
    "bearing": np.array([14.0, 4.5, 0.0, -40.0, 3.0, -8.0]),
    "seal": np.array([6.0, 0.8, -1.8, 0.0, 0.0, -28.0]),
    "motor": np.array([18.0, 1.2, 0.0, -110.0, 9.0, 0.0]),
}


@dataclass
class Reading:
    values: np.ndarray        # one value per sensor, NaN when missing
    steps_to_failure: int     # -1 while no failure is developing
    mode: str                 # "" while healthy


class Machine:
    """Stateful generator for one machine."""

    def __init__(self, seed: int, missing_rate: float = 0.02,
                 healthy_range: tuple[int, int] = (300, 1200),
                 first_healthy: int | None = None, drift_per_step: float = 0.0):
        self.rng = np.random.default_rng(seed)
        self.missing_rate = missing_rate
        self.healthy_range = healthy_range
        self.drift_per_step = drift_per_step
        self.step = 0
        self._new_cycle(first_healthy)

    def _new_cycle(self, healthy: int | None = None) -> None:
        self.healthy_left = healthy if healthy is not None else int(self.rng.integers(*self.healthy_range))
        self.degrade_len = int(self.rng.integers(HORIZON, 3 * HORIZON))
        self.degrade_step = 0
        self.mode = str(self.rng.choice(list(FAILURE_MODES)))
        self.severity = self.rng.uniform(0.8, 1.2)
        # Calibration offset, fixed per cycle, so the model tolerates small sensor bias.
        self.offset = self.rng.normal(0.0, 0.5, len(SENSORS)) * NOISE

    def next(self) -> Reading:
        load = np.sin(2 * np.pi * self.step * SAMPLE_MINUTES / (24 * 60))
        values = BASELINE + load * LOAD_EFFECT + self.offset + self.rng.normal(0.0, NOISE)
        values[0] += min(self.drift_per_step * self.step, 6.0)    # slow sensor drift, capped
        self.step += 1

        steps_to_failure, mode = -1, ""
        if self.healthy_left > 0:
            self.healthy_left -= 1
        else:
            self.degrade_step += 1
            progress = self.degrade_step / self.degrade_len
            values += FAILURE_MODES[self.mode] * self.severity * progress ** 1.6
            steps_to_failure, mode = self.degrade_len - self.degrade_step, self.mode
            if steps_to_failure == 0:
                self._new_cycle()

        values[self.rng.random(len(SENSORS)) < self.missing_rate] = np.nan
        return Reading(values, steps_to_failure, mode)


def history(machine_id: int, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (sensor matrix, steps-to-failure) for one machine."""
    machine = Machine(seed + machine_id)
    readings = [machine.next() for _ in range(steps)]
    return (np.array([r.values for r in readings]),
            np.array([r.steps_to_failure for r in readings]))


def live_messages(n_machines: int, seed: int = 2024) -> Iterator[list[dict]]:
    """Yield one batch of JSON-ready messages (one per machine) per tick, forever.

    The first failures are staggered so that a demo shows alerts within minutes,
    and the last machine has a drifting temperature sensor.
    """
    machines = [
        Machine(seed + i, healthy_range=(300, 900), first_healthy=60 + 120 * i,
                drift_per_step=0.02 if i == n_machines - 1 and n_machines > 1 else 0.0)
        for i in range(n_machines)
    ]
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    while True:
        batch = []
        for i, machine in enumerate(machines):
            values = machine.next().values
            batch.append({
                "machine_id": f"M-{i + 1:02d}",
                "timestamp": timestamp.isoformat(),
                **{name: None if np.isnan(v) else round(float(v), 3)
                   for name, v in zip(SENSORS, values)},
            })
        yield batch
        timestamp += timedelta(minutes=SAMPLE_MINUTES)
