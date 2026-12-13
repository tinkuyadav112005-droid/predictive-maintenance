# Deployment runbook

## 1. Prerequisites
Docker with Compose v2, about 4 GB free RAM, port 8000 free.

## 2. Configure (optional)
```bash
cp .env.example .env
```
| Variable | Default | Meaning |
|---|---|---|
| ALERT_THRESHOLD | 0.7 | Probability that raises an alert |
| WEBHOOK_URL | bundled receiver | Slack-compatible or any JSON webhook |
| SMTP_* and ALERT_EMAIL_TO | unset | E-mail alerts (use an app password) |
| INTERVAL_S | 0.5 | Seconds between readings |
| MACHINES | 6 | Simulated fleet size |

## 3. Deploy
```bash
docker compose up -d --build --wait
```
The build trains the model, so the first build takes a few minutes.

## 4. Verify
```bash
docker compose ps                      # all services running, scorer healthy
curl http://localhost:8000/health      # {"status":"ok"}
docker compose logs webhook            # WEBHOOK RECEIVED lines after about a minute
```

## 5. Operate
| Task | Command |
|---|---|
| Follow logs | `docker compose logs -f scorer` |
| Restart the scorer | `docker compose restart scorer` |
| Apply new settings | `docker compose up -d` |
| Retrain and redeploy | `docker compose build --no-cache scorer && docker compose up -d` |
| Stop | `docker compose down` |

## 6. Troubleshooting
| Symptom | Likely cause and fix |
|---|---|
| `/health` returns 503 | No data for 30 s. Check `docker compose logs producer kafka`. |
| Cards show "Warming up" | Normal until each machine has 36 readings. |
| Delivery shows `failed` | Check WEBHOOK_URL or SMTP settings and the scorer logs. |
| Kafka unhealthy | `docker compose down && docker compose up -d`. |
| "different feature set" error | Model and code do not match; rebuild the image. |

## 7. Responding to an alert
1. Open the machine on the dashboard and see which sensors are moving.
2. Rising vibration and temperature suggests a bearing fault; falling pressure and oil
   quality a seal fault; rising current with falling rpm a motor fault.
3. Schedule an inspection within 24 hours and record the outcome as a training label.

## 8. Drift and retraining
If a card shows "Check sensor", inspect and recalibrate that sensor first. Retrain when
sensors are replaced, operating conditions change, or missed failures and false alarms rise.

## 9. Before real production use
Add TLS and authentication, Kafka replication, persistent storage for window state and
alerts, a model registry, and train on real labelled history (replace `history()` in
`pdm/simulator.py`).
