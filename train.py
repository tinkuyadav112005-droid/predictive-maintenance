"""Train the 24-hour failure classifier and write the model and its metrics.

Usage: python -m pdm.train
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import HORIZON, SAMPLE_MINUTES, WINDOW, Settings
from .features import FEATURE_NAMES, build_features
from .simulator import history

SEED = 7


def windows_of(values: np.ndarray) -> np.ndarray:
    """All full sliding windows of one series, shape (n, WINDOW, sensors)."""
    return sliding_window_view(values, WINDOW, axis=0).transpose(0, 2, 1)


def make_dataset(machine_ids: range, steps: int, fill: np.ndarray, stride: int):
    """Build features and labels. Label 1 means failure within the next 24 hours."""
    xs, ys, ttf = [], [], []
    for machine_id in machine_ids:
        values, to_failure = history(machine_id, steps, seed=SEED * 1000)
        target = to_failure[WINDOW - 1:][::stride]
        xs.append(build_features(windows_of(values)[::stride], fill))
        ys.append((target >= 0) & (target < HORIZON))
        ttf.append(target)
    return np.vstack(xs), np.concatenate(ys).astype(int), ttf


def event_metrics(probabilities: np.ndarray, ttf: list[np.ndarray], threshold: float) -> dict:
    """Operational view: failures caught, warning time and false alarm rate."""
    caught, lead_hours, false_alarms, total_steps, start = [], [], 0, 0, 0
    for target in ttf:
        p = probabilities[start:start + len(target)]
        start += len(target)
        total_steps += len(target)
        above = p >= threshold
        for end in np.flatnonzero(target == 0):
            first = max(0, end - HORIZON)
            hits = np.flatnonzero(above[first:end + 1])
            caught.append(hits.size > 0)
            if hits.size:
                lead_hours.append((end - first - hits[0]) * SAMPLE_MINUTES / 60)
        # A false alarm is a new crossing while the machine is healthy.
        rising = above & ~np.r_[False, above[:-1]]
        false_alarms += int((rising & (target < 0)).sum())
    machine_days = total_steps * SAMPLE_MINUTES / (60 * 24)
    return {
        "failures_in_test": len(caught),
        "failures_detected_pct": round(100 * float(np.mean(caught)), 1),
        "median_warning_hours": round(float(np.median(lead_hours)), 1) if lead_hours else 0.0,
        "false_alarms_per_machine_30d": round(30 * false_alarms / machine_days, 2),
    }


def scores(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p >= threshold, average="binary", zero_division=0)
    return {name: round(float(value), 3) for name, value in [
        ("precision", precision), ("recall", recall), ("f1", f1),
        ("roc_auc", roc_auc_score(y, p)), ("pr_auc", average_precision_score(y, p))]}


def train(model_path: str, machines: int = 60, steps: int = 6000, trees: int = 120) -> dict:
    threshold = Settings().threshold
    split = int(machines * 0.75)     # split by machine, so no window leaks into the test set

    train_values = np.vstack([history(i, steps, seed=SEED * 1000)[0] for i in range(split)])
    fill = np.nanmedian(train_values, axis=0)
    x_train, y_train, ttf_train = make_dataset(range(split), steps, fill, stride=3)
    x_test, y_test, ttf_test = make_dataset(range(split, machines), steps, fill, stride=1)

    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    baseline.fit(x_train, y_train)
    model = RandomForestClassifier(
        n_estimators=trees, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]

    # Healthy-operation statistics, used by the serving-side drift monitor.
    healthy = train_values[np.concatenate(
        [history(i, steps, seed=SEED * 1000)[1] for i in range(split)]) < 0]

    metrics = {
        "threshold": threshold,
        "train_rows": len(y_train),
        "test_rows": len(y_test),
        "positive_rate": round(float(y_test.mean()), 3),
        "random_forest": scores(y_test, probabilities, threshold),
        "logistic_baseline": scores(y_test, baseline.predict_proba(x_test)[:, 1], threshold),
        "events": event_metrics(probabilities, ttf_test, threshold),
        "top_features": [
            [FEATURE_NAMES[i], round(float(model.feature_importances_[i]), 3)]
            for i in np.argsort(model.feature_importances_)[::-1][:8]],
    }

    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.n_jobs = 1    # serving scores small batches; thread fan-out would only add latency
    joblib.dump({
        "model": model, "fill": fill, "features": FEATURE_NAMES,
        "healthy_mean": np.nanmean(healthy, axis=0), "healthy_std": np.nanstd(healthy, axis=0),
    }, path, compress=3)
    path.with_name("metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Settings().model_path)
    print(json.dumps(train(parser.parse_args().output), indent=2))
