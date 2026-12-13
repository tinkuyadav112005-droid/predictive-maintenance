import numpy as np
import pytest

from pdm.alerting import AlertRule, Notifier
from pdm.bus import MemoryBus, _decode
from pdm.config import SENSORS, WINDOW, Settings
from pdm.features import FEATURE_NAMES, build_features
from pdm.scoring import Scorer
from pdm.service import Pipeline, create_app
from pdm.simulator import live_messages
from pdm.train import train


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("model") / "model.joblib")
    train(path, machines=12, steps=3000, trees=30)
    return path


def result(probability, machine="M-01"):
    return {"machine_id": machine, "probability": probability,
            "timestamp": "2026-01-01T00:00:00+00:00", "readings": {}}


def test_features_handle_missing_values():
    windows = np.full((2, WINDOW, len(SENSORS)), np.nan)
    windows[1] = 5.0
    features = build_features(windows, np.ones(len(SENSORS)))
    assert features.shape == (2, len(FEATURE_NAMES))
    assert np.isfinite(features).all()


def test_alert_debounces_and_rearms():
    rule = AlertRule(threshold=0.7, confirm=3)
    fired = [rule.update(result(p)) is not None
             for p in [0.8, 0.8, 0.8, 0.9, 0.6, 0.9, 0.2, 0.8, 0.8, 0.8]]
    assert fired == [False, False, True, False, False, False, False, False, False, True]


def test_scorer_rejects_bad_and_duplicate_messages(model_path):
    scorer = Scorer(model_path)
    message = next(live_messages(1))[0]
    scorer.process([message, message, {"machine_id": "M-01"}, None,
                    {**message, "timestamp": "2026-01-01T00:10:00+00:00", "rpm": "junk"}])
    assert scorer.stats["processed"] == 2
    assert scorer.stats["out_of_order"] == 1
    assert scorer.stats["invalid"] == 2


def test_scorer_resets_after_source_restart(model_path):
    scorer = Scorer(model_path)
    first = next(live_messages(1))[0]
    scorer.process([{**first, "timestamp": "2026-03-01T00:00:00+00:00"}])
    assert scorer.process([first])[0]["warmup"] == 1 / WINDOW


def test_stream_raises_alert_and_api_exposes_it(model_path):
    pipeline = Pipeline(Scorer(model_path), AlertRule(0.7), Notifier(Settings(webhook_url="")))
    stream = live_messages(2)
    for _ in range(700):
        pipeline.handle(next(stream))
    client = create_app(pipeline).test_client()

    state = client.get("/api/state").get_json()
    assert {a["machine_id"] for a in state["alerts"]} >= {"M-01"}
    assert client.get("/health").status_code == 200
    assert client.get("/api/machines/M-01").get_json()
    assert client.get("/api/machines/unknown").status_code == 404
    assert client.get("/").status_code == 200


def test_webhook_failure_is_reported(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    notifier = Notifier(Settings(webhook_url="http://127.0.0.1:1/none"))
    alert = {"machine_id": "M-01", "message": "test", "readings": {}}
    notifier.deliver(alert)
    assert alert["delivery"] == "failed"


def test_bus_batches_and_ignores_corrupt_payloads():
    bus = MemoryBus()
    bus.publish([{"n": i} for i in range(5)])
    assert len(bus.poll(max_messages=3)) == 3
    assert _decode(b"not json") is None
