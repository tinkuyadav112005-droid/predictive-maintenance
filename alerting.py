"""Alert rules and delivery by webhook and e-mail."""
from __future__ import annotations

import logging
import queue
import smtplib
import threading
import time
from collections import Counter
from email.message import EmailMessage

import requests

from .config import Settings

log = logging.getLogger(__name__)


class AlertRule:
    """Fire once per incident.

    Debounce: `confirm` consecutive scores must reach the threshold.
    Hysteresis: the alert re-arms only after the probability falls below `clear_below`.
    """

    def __init__(self, threshold: float, confirm: int = 3, clear_below: float | None = None):
        self.threshold = threshold
        self.confirm = confirm
        self.clear_below = threshold - 0.2 if clear_below is None else clear_below
        self.streak: Counter = Counter()
        self.active: set[str] = set()

    def update(self, result: dict) -> dict | None:
        machine, probability = result["machine_id"], result["probability"]
        if probability is None:
            return None
        if probability < self.clear_below:
            self.active.discard(machine)
        self.streak[machine] = self.streak[machine] + 1 if probability >= self.threshold else 0
        if machine in self.active or self.streak[machine] < self.confirm:
            return None
        self.active.add(machine)
        return {
            "machine_id": machine,
            "timestamp": result["timestamp"],
            "probability": round(probability, 3),
            "threshold": self.threshold,
            "readings": result["readings"],
            "message": f"{machine}: {probability:.0%} probability of failure within 24 hours",
        }


class Notifier:
    """Deliver alerts on a background thread so a slow endpoint never stalls scoring."""

    def __init__(self, settings: Settings, retries: int = 3):
        self.settings = settings
        self.retries = retries
        self.queue: queue.Queue = queue.Queue(maxsize=1000)
        threading.Thread(target=self._run, daemon=True, name="notifier").start()

    def send(self, alert: dict) -> None:
        try:
            self.queue.put_nowait(alert)
        except queue.Full:
            alert["delivery"] = "dropped"
            log.error("Alert queue full, dropped: %s", alert["message"])

    def _run(self) -> None:
        while True:
            alert = self.queue.get()
            try:
                self.deliver(alert)
            except Exception:                      # keep the worker alive
                alert["delivery"] = "failed"
                log.exception("Alert delivery crashed")
            finally:
                self.queue.task_done()

    def deliver(self, alert: dict) -> None:
        log.warning("ALERT %s", alert["message"])
        channels = [send for enabled, send in (
            (self.settings.webhook_url, self._webhook),
            (self.settings.smtp_host and self.settings.alert_email_to, self._email),
        ) if enabled]
        if not channels:
            alert["delivery"] = "logged only"
            return
        results = [self._with_retries(send, alert) for send in channels]
        alert["delivery"] = "sent" if all(results) else "failed"

    def _with_retries(self, send, alert: dict) -> bool:
        for attempt in range(1, self.retries + 1):
            try:
                send(alert)
                return True
            except (OSError, smtplib.SMTPException, requests.RequestException) as error:
                log.warning("Delivery attempt %d failed: %s", attempt, type(error).__name__)
                if attempt < self.retries:
                    time.sleep(2 ** (attempt - 1))
        return False

    def _webhook(self, alert: dict) -> None:
        # "text" lets Slack-compatible webhooks render the alert directly.
        payload = {**{k: v for k, v in alert.items() if k != "delivery"}, "text": alert["message"]}
        requests.post(self.settings.webhook_url, json=payload, timeout=5).raise_for_status()

    def _email(self, alert: dict) -> None:
        s = self.settings
        mail = EmailMessage()
        mail["Subject"] = f"[Maintenance alert] {alert['machine_id']}"
        mail["From"] = s.smtp_user or "alerts@localhost"
        mail["To"] = s.alert_email_to
        readings = "\n".join(f"  {k}: {v}" for k, v in alert["readings"].items())
        mail.set_content(f"{alert['message']}\nTime: {alert['timestamp']}\n\nReadings:\n{readings}\n")
        with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=10) as smtp:
            smtp.starttls()
            if s.smtp_user:
                smtp.login(s.smtp_user, s.smtp_password)
            smtp.send_message(mail)
