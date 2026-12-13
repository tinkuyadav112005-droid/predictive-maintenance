# Predictive Maintenance Dashboard with Real-Time Alerts

Streams six sensor metrics from a fleet of machines, predicts the probability of failure
within 24 hours, shows it on a live dashboard and sends a webhook or e-mail alert when
the probability reaches 0.7.

![Dashboard during an alert](docs/dashboard.png)

## Quick start

With Docker:

```bash
docker compose up --build
```

Open http://localhost:8000 and watch alerts arrive with `docker compose logs -f webhook`.
The first alert appears after about a minute.

Without Docker or Kafka (Python 3.12+):

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pdm.train
python -m pdm.service
```

## Architecture

```mermaid
flowchart LR
  P[Sensor simulator] -->|JSON, keyed by machine| K[(Kafka)]
  K --> S[Scorer: validate, window, impute]
  H[Simulated labelled history] --> T[Training] --> M[Random Forest]
  M --> S
  S --> D[Dashboard and REST API]
  S --> A[Alert rule] --> W[Webhook / e-mail]
```

## Data

Data is **synthetic**. Each machine runs healthy, then degrades over 1 to 3 days until it
fails (bearing, seal or motor fault), and is repaired. One reading is 10 minutes of machine
time; the live demo replays one reading every 0.5 s.

Sensors: temperature, vibration, pressure, rotational speed, motor current, oil quality.

## Model

- Label: 1 if the machine fails within the next 24 hours.
- Features: last value, mean, standard deviation, trend and missing share for each sensor
  over a 6-hour window. Training and serving use the same function.
- Split by machine: 45 machines for training, 15 unseen machines for testing.

| Test metric (threshold 0.7) | Random Forest | Logistic regression baseline |
|---|---|---|
| Precision | 0.939 | 0.921 |
| Recall | 0.814 | 0.808 |
| F1 | 0.872 | 0.861 |
| ROC-AUC | 0.989 | 0.989 |
| PR-AUC | 0.954 | 0.948 |

On the 76 failures in the test set, all were flagged before failure, with a median warning
of 20.5 hours and no new alerts raised on healthy machines.

**Interpretation.** The strongest features are the latest temperature, vibration and oil
quality, which match the simulated fault types. The forest is only slightly better than
logistic regression, and these scores are optimistic because the faults are simulated with
smooth, repeatable patterns. Expect lower performance on real equipment.

## Robustness

| Problem | Handling |
|---|---|
| Missing values | Forward fill inside the window, training median for leading gaps |
| Sensor offline | Flagged on the dashboard after 6 consecutive missing readings |
| Sensor drift | Training adds random calibration offsets; a monitor flags a single shifted sensor |
| High-velocity stream | Micro-batches; only the newest window per machine is scored |
| Bad, duplicate or late messages | Rejected and counted |
| Noisy probability | Alert needs 3 scores above threshold and re-arms below 0.5 |
| Slow or failing webhook | Background thread with retries |

The scorer alone handled about 18,000 messages/s with 500 machines on a 2-core machine
(excludes Kafka and network time).

## Project layout

```
pdm/
  config.py      settings and constants
  simulator.py   synthetic sensor data
  features.py    shared feature engineering
  train.py       training and evaluation
  scoring.py     stream validation, scoring, drift monitor
  alerting.py    alert rule, webhook and e-mail delivery
  bus.py         Kafka and in-memory transport
  producer.py    stream publisher
  service.py     consumer, REST API, dashboard server
  static/        dashboard
tests/           automated tests (pip install -r requirements-dev.txt && python -m pytest)
```

See [RUNBOOK.md](RUNBOOK.md) for deployment and operations.

## Limitations

- Synthetic data; retrain and re-validate on real maintenance records before real use.
- The drift monitor is a heuristic: it can miss slow drift or confuse early wear with drift.
- Windows and alert history are held in memory, so a restart needs 6 hours of machine time
  per machine to warm up, and one scorer instance is supported.
- The dashboard has no authentication; it is bound to localhost by default.
