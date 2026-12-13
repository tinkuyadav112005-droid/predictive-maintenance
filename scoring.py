"""Stateful stream scoring: validation, windowing, prediction and drift detection."""
from __future__ import annotations

import logging
from collections import Counter, deque
from datetime import datetime, timedelta

import joblib
import numpy as np

from .config import SENSORS, WINDOW
from .features import FEATURE_NAMES, build_features

log = logging.getLogger(__name__)

RESTART_GAP = timedelta(days=1)   # a jump back this large means the source restarted
DRIFT_ALPHA = 1 / 144             # EWMA smoothing, roughly one day of readings
DRIFT_Z = 2.0
DRIFT_MAX_PROBABILITY = 0.35


def _to_float(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) else np.nan


class MachineState:
    def __init__(self) -> None:
        self.window: deque = deque(maxlen=WINDOW)
        self.timestamp: datetime | None = None
        self.ewma: np.ndarray | None = None


class Scorer:
    def __init__(self, model_path: str) -> None:
        bundle = joblib.load(model_path)    # only load model files you built yourself
        if tuple(bundle["features"]) != FEATURE_NAMES:
            raise ValueError("Model was trained with a different feature set; retrain it.")
        self.model = bundle["model"]
        self.fill = bundle["fill"]
        self.healthy_mean = bundle["healthy_mean"]
        self.healthy_std = bundle["healthy_std"]
        self.machines: dict[str, MachineState] = {}
        self.stats: Counter = Counter()

    def _ingest(self, message: dict) -> str | None:
        """Validate one message and add it to its machine's window."""
        try:
            machine_id = str(message["machine_id"])
            timestamp = datetime.fromisoformat(message["timestamp"])
            values = np.array([_to_float(message.get(name)) for name in SENSORS])
            state = self.machines.setdefault(machine_id, MachineState())
            if state.timestamp is not None and timestamp <= state.timestamp:
                if state.timestamp - timestamp < RESTART_GAP:
                    self.stats["out_of_order"] += 1
                    return None
                state = self.machines[machine_id] = MachineState()
        except (KeyError, TypeError, ValueError, AttributeError):
            self.stats["invalid"] += 1
            log.warning("Dropped invalid message: %.200r", message)
            return None

        state.timestamp = timestamp
        state.window.append(values)
        observed = np.where(np.isnan(values), self.healthy_mean, values)
        previous = self.healthy_mean if state.ewma is None else state.ewma
        state.ewma = previous + DRIFT_ALPHA * (observed - previous)
        self.stats["processed"] += 1
        self.stats["missing_values"] += int(np.isnan(values).sum())
        return machine_id

    def process(self, messages: list[dict]) -> list[dict]:
        """Ingest a micro-batch and score each affected machine once.

        Scoring only the newest window per machine, in a single model call, keeps
        latency bounded when the stream is faster than the model.
        """
        touched = dict.fromkeys(filter(None, map(self._ingest, messages)))
        if not touched:
            return []

        ready = [m for m in touched if len(self.machines[m].window) == WINDOW]
        probabilities = {}
        if ready:
            windows = np.stack([np.stack(self.machines[m].window) for m in ready])
            predicted = self.model.predict_proba(build_features(windows, self.fill))[:, 1]
            probabilities = dict(zip(ready, predicted.tolist()))

        return [self._result(m, probabilities.get(m)) for m in touched]

    def _result(self, machine_id: str, probability: float | None) -> dict:
        state = self.machines[machine_id]
        latest = state.window[-1]
        recent = np.stack(list(state.window)[-6:])
        offline = [s for s, gone in zip(SENSORS, np.isnan(recent).all(axis=0))
                   if gone and len(recent) == 6]

        # A developing fault also shifts sensors, so it must not count towards drift.
        if probability is not None and probability >= DRIFT_MAX_PROBABILITY:
            state.ewma = None

        # Drift: exactly one sensor has wandered while the model sees no failure pattern.
        average = self.healthy_mean if state.ewma is None else state.ewma
        shifted = np.flatnonzero(np.abs(average - self.healthy_mean) / self.healthy_std > DRIFT_Z)
        drifting = probability is not None and shifted.size == 1
        return {
            "machine_id": machine_id,
            "timestamp": state.timestamp.isoformat(),
            "probability": probability,
            "readings": {s: None if np.isnan(v) else float(v) for s, v in zip(SENSORS, latest)},
            "warmup": len(state.window) / WINDOW,
            "drift": SENSORS[shifted[0]] if drifting else None,
            "offline": offline,
        }
