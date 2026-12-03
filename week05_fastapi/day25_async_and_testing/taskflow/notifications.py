"""A stand-in for sending an email or a Slack message.

Runs as a BackgroundTask: the client gets its response first, then this runs.
For heavy or must-not-be-lost work, use a real queue (Celery, RQ, Arq) instead.
"""
import time
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path("notifications.log")


def notify_task_created(username: str, title: str) -> None:
    time.sleep(0.5)  # pretend this is a slow email API
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with LOG_FILE.open("a") as f:
        f.write(f"{stamp} to={username} subject='New task: {title}'\n")
