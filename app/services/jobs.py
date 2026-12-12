# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\services\jobs.py
"""Minimal in-memory job tracker for long tasks run with FastAPI BackgroundTasks.

Enough for one user on one laptop; jobs are lost when the server restarts (stated limit).
Only one job of a given kind runs at a time, so two training runs cannot overlap.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from app.core.errors import AppError

logger = logging.getLogger(__name__)


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, kind: str) -> dict[str, Any]:
        with self._lock:
            if any(j["kind"] == kind and j["status"] in ("queued", "running") for j in self._jobs.values()):
                raise AppError(409, "job_running", f"A '{kind}' job is already running; wait for it to finish.")
            job = {
                "job_id": str(uuid.uuid4()),
                "kind": kind,
                "status": "queued",
                "created_at": utc_now(),
                "started_at": None,
                "finished_at": None,
                "error": None,
                "result": None,
            }
            self._jobs[job["job_id"]] = job
            return dict(job)

    def get(self, job_id: str) -> dict[str, Any] | None:
        job = self._jobs.get(job_id)
        return dict(job) if job else None

    def run(self, job_id: str, task: Callable[[], dict[str, Any]]) -> None:
        """Executed by BackgroundTasks after the response is sent."""
        job = self._jobs[job_id]
        job.update(status="running", started_at=utc_now())
        try:
            job["result"] = task()
            job["status"] = "done"
        except Exception as exc:  # reported through the status endpoint
            logger.exception("Job %s (%s) failed", job_id, job["kind"])
            job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            job["finished_at"] = utc_now()
