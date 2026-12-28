from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from threading import RLock
from typing import Protocol
from uuid import uuid4

from footballvision.infrastructure.database import connect
from footballvision.infrastructure.job_queue import JobQueue
from footballvision.matches.service import MatchNotFoundError, MatchRepository


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobNotFoundError(Exception):
    pass


class InvalidJobTransitionError(Exception):
    pass


class JobRepository(Protocol):
    def add(self, job: AnalysisJob) -> AnalysisJob: ...
    def get(self, job_id: str) -> AnalysisJob | None: ...
    def get_by_run_id(self, run_id: str) -> AnalysisJob | None: ...
    def update(self, job: AnalysisJob) -> AnalysisJob: ...
    def list_for_match(self, match_id: str) -> list[AnalysisJob]: ...


class AnalysisJob:
    def __init__(
        self,
        *,
        match_id: str,
        configuration: dict[str, object],
        run_id: str | None = None,
        job_id: str | None = None,
    ) -> None:
        self.id = job_id or str(uuid4())
        self.run_id = run_id or self.id
        self.match_id = match_id
        self.configuration = dict(configuration)
        self.status = JobStatus.QUEUED
        self.attempt = 1
        self.error_code: str | None = None
        self.error_message: str | None = None
        self.retryable = True
        self.created_at = datetime.now(UTC)
        self.updated_at = self.created_at
        self.started_at: datetime | None = None
        self.finished_at: datetime | None = None
        self.processed_frames = 0
        self.total_frames = 0
        self.artifacts: dict[str, str] = {}

    def _transition(self, status: JobStatus) -> None:
        allowed: dict[JobStatus, set[JobStatus]] = {
            JobStatus.QUEUED: {JobStatus.RUNNING, JobStatus.CANCELLED},
            JobStatus.RUNNING: {
                JobStatus.SUCCEEDED,
                JobStatus.FAILED,
                JobStatus.CANCELLED,
            },
            JobStatus.SUCCEEDED: set(),
            JobStatus.FAILED: {JobStatus.QUEUED},
            JobStatus.CANCELLED: {JobStatus.QUEUED},
        }
        if status not in allowed[self.status]:
            raise InvalidJobTransitionError(
                f"Cannot transition analysis job from '{self.status.value}' to '{status.value}'"
            )
        self.status = status
        self.updated_at = datetime.now(UTC)

    def start(self) -> None:
        self._transition(JobStatus.RUNNING)
        self.started_at = datetime.now(UTC)

    def succeed(self) -> None:
        self._transition(JobStatus.SUCCEEDED)
        self.finished_at = datetime.now(UTC)

    def fail(self, code: str, message: str, retryable: bool = True) -> None:
        self._transition(JobStatus.FAILED)
        self.error_code = code
        self.error_message = message
        self.retryable = retryable
        self.finished_at = datetime.now(UTC)

    def cancel(self) -> None:
        self._transition(JobStatus.CANCELLED)
        self.finished_at = datetime.now(UTC)

    def retry(self) -> None:
        if not self.retryable:
            raise InvalidJobTransitionError("This analysis job is not retryable")
        self._transition(JobStatus.QUEUED)
        self.attempt += 1
        self.error_code = None
        self.error_message = None
        self.started_at = None
        self.finished_at = None
        self.processed_frames = 0
        self.total_frames = 0
        self.artifacts = {}

    def to_response(self) -> dict[str, object]:
        return {
            "id": self.id,
            "run_id": self.run_id,
            "match_id": self.match_id,
            "status": self.status.value,
            "configuration": dict(self.configuration),
            "attempt": self.attempt,
            "progress": {
                "processed_frames": self.processed_frames,
                "total_frames": self.total_frames,
                "fraction": (
                    min(1.0, self.processed_frames / self.total_frames)
                    if self.total_frames > 0
                    else 0.0
                ),
            },
            "artifacts": {
                name: f"/api/v1/analysis-runs/{self.id}/artifacts/{name}" for name in self.artifacts
            },
            "error": (
                {
                    "code": self.error_code,
                    "message": self.error_message,
                    "retryable": self.retryable,
                }
                if self.error_code
                else None
            ),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class InMemoryJobRepository(JobRepository):
    def __init__(self) -> None:
        self._jobs: dict[str, AnalysisJob] = {}
        self._run_ids: dict[str, AnalysisJob] = {}

    def add(self, job: AnalysisJob) -> AnalysisJob:
        self._jobs[job.id] = job
        self._run_ids[job.run_id] = job
        return job

    def get(self, job_id: str) -> AnalysisJob | None:
        return self._jobs.get(job_id)

    def get_by_run_id(self, run_id: str) -> AnalysisJob | None:
        return self._run_ids.get(run_id)

    def update(self, job: AnalysisJob) -> AnalysisJob:
        self._jobs[job.id] = job
        self._run_ids[job.run_id] = job
        return job

    def list_for_match(self, match_id: str) -> list[AnalysisJob]:
        return sorted(
            (job for job in self._jobs.values() if job.match_id == match_id),
            key=lambda job: job.created_at,
            reverse=True,
        )


class SqliteJobRepository(JobRepository):
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        with connect(database_path):
            pass

    def add(self, job: AnalysisJob) -> AnalysisJob:
        with connect(self.database_path) as connection:
            connection.execute(
                """INSERT INTO analysis_jobs
                (id, run_id, match_id, configuration, status, attempt, error_code,
                 error_message, retryable, created_at, updated_at, started_at, finished_at,
                 processed_frames, total_frames, artifacts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                self._values(job),
            )
        return job

    def get(self, job_id: str) -> AnalysisJob | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def get_by_run_id(self, run_id: str) -> AnalysisJob | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                "SELECT * FROM analysis_jobs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def list_for_match(self, match_id: str) -> list[AnalysisJob]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT * FROM analysis_jobs WHERE match_id = ? ORDER BY created_at DESC",
                (match_id,),
            ).fetchall()
        return [self._from_row(row) for row in rows]

    def update(self, job: AnalysisJob) -> AnalysisJob:
        with connect(self.database_path) as connection:
            connection.execute(
                """UPDATE analysis_jobs SET run_id=?, match_id=?, configuration=?, status=?,
                attempt=?, error_code=?, error_message=?, retryable=?, created_at=?, updated_at=?,
                started_at=?, finished_at=?, processed_frames=?, total_frames=?, artifacts=?
                WHERE id=?""",
                (*self._values(job)[1:], job.id),
            )
        return job

    def claim_next(self) -> AnalysisJob | None:
        """Atomically remove and claim one queued row for a single local worker."""
        with connect(self.database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            while True:
                row = connection.execute(
                    """SELECT j.* FROM queued_jobs q JOIN analysis_jobs j ON j.id=q.job_id
                    ORDER BY q.enqueued_at, q.job_id LIMIT 1"""
                ).fetchone()
                if row is None:
                    return None
                connection.execute("DELETE FROM queued_jobs WHERE job_id = ?", (row["id"],))
                if row["status"] != JobStatus.QUEUED.value:
                    continue
                now = datetime.now(UTC).isoformat()
                connection.execute(
                    """UPDATE analysis_jobs SET status=?, started_at=?, updated_at=?
                    WHERE id=? AND status=?""",
                    (JobStatus.RUNNING.value, now, now, row["id"], JobStatus.QUEUED.value),
                )
                claimed = connection.execute(
                    "SELECT * FROM analysis_jobs WHERE id = ?", (row["id"],)
                ).fetchone()
                return self._from_row(claimed)

    def update_progress(self, job_id: str, processed_frames: int, total_frames: int) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """UPDATE analysis_jobs SET processed_frames=?, total_frames=?, updated_at=?
                WHERE id=? AND status=?""",
                (
                    processed_frames,
                    total_frames,
                    datetime.now(UTC).isoformat(),
                    job_id,
                    JobStatus.RUNNING.value,
                ),
            )

    def finish(
        self,
        job_id: str,
        status: JobStatus,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
        artifacts: dict[str, str] | None = None,
        processed_frames: int | None = None,
        total_frames: int | None = None,
        attempt: int | None = None,
    ) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """UPDATE analysis_jobs SET status=?, error_code=?, error_message=?,
                artifacts=COALESCE(?, artifacts), processed_frames=COALESCE(?, processed_frames),
                total_frames=COALESCE(?, total_frames), finished_at=?, updated_at=?
                WHERE id=? AND status=? AND (? IS NULL OR attempt=?)""",
                (
                    status.value,
                    error_code,
                    error_message,
                    json.dumps(artifacts) if artifacts is not None else None,
                    processed_frames,
                    total_frames,
                    datetime.now(UTC).isoformat(),
                    datetime.now(UTC).isoformat(),
                    job_id,
                    JobStatus.RUNNING.value,
                    attempt,
                    attempt,
                ),
            )

    def recover_stale_running(self, stale_after_seconds: int = 300) -> int:
        cutoff = (datetime.now(UTC) - timedelta(seconds=stale_after_seconds)).isoformat()
        now = datetime.now(UTC).isoformat()
        with connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT id FROM analysis_jobs WHERE status=? AND updated_at <= ?",
                (JobStatus.RUNNING.value, cutoff),
            ).fetchall()
            for row in rows:
                connection.execute(
                    """UPDATE analysis_jobs SET status=?, started_at=NULL, updated_at=?
                    WHERE id=? AND status=?""",
                    (JobStatus.QUEUED.value, now, row["id"], JobStatus.RUNNING.value),
                )
                connection.execute(
                    "INSERT OR REPLACE INTO queued_jobs(job_id, enqueued_at) VALUES (?, ?)",
                    (row["id"], now),
                )
        return len(rows)

    @staticmethod
    def _values(job: AnalysisJob) -> tuple[object, ...]:
        return (
            job.id,
            job.run_id,
            job.match_id,
            json.dumps(job.configuration),
            job.status.value,
            job.attempt,
            job.error_code,
            job.error_message,
            int(job.retryable),
            job.created_at.isoformat(),
            job.updated_at.isoformat(),
            job.started_at.isoformat() if job.started_at else None,
            job.finished_at.isoformat() if job.finished_at else None,
            job.processed_frames,
            job.total_frames,
            json.dumps(job.artifacts),
        )

    @staticmethod
    def _from_row(row: sqlite3.Row) -> AnalysisJob:
        job = AnalysisJob(
            match_id=row["match_id"],
            configuration=json.loads(row["configuration"]),
            run_id=row["run_id"],
            job_id=row["id"],
        )
        job.status = JobStatus(row["status"])
        job.attempt = row["attempt"]
        job.error_code = row["error_code"]
        job.error_message = row["error_message"]
        job.retryable = bool(row["retryable"])
        job.created_at = datetime.fromisoformat(row["created_at"])
        job.updated_at = datetime.fromisoformat(row["updated_at"])
        job.started_at = datetime.fromisoformat(row["started_at"]) if row["started_at"] else None
        job.finished_at = datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else None
        job.processed_frames = row["processed_frames"]
        job.total_frames = row["total_frames"]
        job.artifacts = json.loads(row["artifacts"])
        return job


class JobService:
    def __init__(
        self,
        repository: JobRepository,
        queue: JobQueue,
        match_repository: MatchRepository,
    ) -> None:
        self.repository = repository
        self.queue = queue
        self.match_repository = match_repository
        self._creation_lock = RLock()

    def create(
        self,
        match_id: str,
        configuration: dict[str, object],
        *,
        run_id: str | None = None,
    ) -> AnalysisJob:
        if self.match_repository.get(match_id) is None:
            raise MatchNotFoundError(f"Match '{match_id}' was not found")

        with self._creation_lock:
            if run_id:
                existing = self.repository.get_by_run_id(run_id)
                if existing is not None:
                    if existing.match_id != match_id:
                        raise InvalidJobTransitionError(
                            f"Run ID '{run_id}' already belongs to another match"
                        )
                    return existing

            job = AnalysisJob(
                match_id=match_id,
                configuration=configuration,
                run_id=run_id,
            )
            self.repository.add(job)
            self.queue.enqueue(job.id, match_id, job.configuration)
            return job

    def get(self, job_id: str) -> AnalysisJob:
        job = self.repository.get(job_id)
        if job is None:
            raise JobNotFoundError(f"Analysis job '{job_id}' was not found")
        return job

    def retry(self, job_id: str) -> AnalysisJob:
        job = self.get(job_id)
        job.retry()
        self.repository.update(job)
        self.queue.enqueue(job.id, job.match_id, job.configuration)
        return job

    def cancel(self, job_id: str) -> AnalysisJob:
        job = self.get(job_id)
        job.cancel()
        self.repository.update(job)
        remove = getattr(self.queue, "remove", None)
        if remove is not None:
            remove(job_id)
        return job

    def fail(self, job_id: str, code: str, message: str, retryable: bool = True) -> AnalysisJob:
        job = self.get(job_id)
        job.fail(code, message, retryable)
        self.repository.update(job)
        return job

    def start(self, job_id: str) -> AnalysisJob:
        job = self.get(job_id)
        job.start()
        return self.repository.update(job)

    def succeed(self, job_id: str) -> AnalysisJob:
        job = self.get(job_id)
        job.succeed()
        return self.repository.update(job)

    def list_for_match(self, match_id: str) -> list[AnalysisJob]:
        return self.repository.list_for_match(match_id)
