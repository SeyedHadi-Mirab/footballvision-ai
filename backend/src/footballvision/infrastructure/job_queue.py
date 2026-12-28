from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from footballvision.infrastructure.database import connect


class JobQueue(Protocol):
    def enqueue(self, job_id: str, match_id: str, configuration: dict[str, object]) -> None: ...


class InMemoryJobQueue:
    """Development queue. It submits durable metadata and no heavy processing."""

    def __init__(self) -> None:
        self.submitted: list[dict[str, object]] = []

    def enqueue(self, job_id: str, match_id: str, configuration: dict[str, object]) -> None:
        self.submitted.append(
            {
                "job_id": job_id,
                "match_id": match_id,
                "configuration": dict(configuration),
            }
        )


class SqliteJobQueue:
    """Durable FIFO queue sharing the local job database with API and worker."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def enqueue(self, job_id: str, match_id: str, configuration: dict[str, object]) -> None:
        del match_id, configuration
        with connect(self.database_path) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO queued_jobs(job_id, enqueued_at) VALUES (?, ?)",
                (job_id, datetime.now(UTC).isoformat()),
            )

    def remove(self, job_id: str) -> None:
        with connect(self.database_path) as connection:
            connection.execute("DELETE FROM queued_jobs WHERE job_id = ?", (job_id,))

    def reconcile(self) -> None:
        """Restore queue rows if a process stopped between job and queue writes."""
        with connect(self.database_path) as connection:
            connection.execute(
                """INSERT OR IGNORE INTO queued_jobs(job_id, enqueued_at)
                SELECT id, created_at FROM analysis_jobs WHERE status='queued'"""
            )
