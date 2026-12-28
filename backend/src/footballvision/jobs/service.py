from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from threading import RLock
from typing import Protocol
from uuid import uuid4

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


class AnalysisJob:
    def __init__(
        self,
        *,
        match_id: str,
        configuration: dict[str, object],
        run_id: str | None = None,
    ) -> None:
        self.id = str(uuid4())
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

    def to_response(self) -> dict[str, object]:
        return {
            "id": self.id,
            "run_id": self.run_id,
            "match_id": self.match_id,
            "status": self.status.value,
            "configuration": dict(self.configuration),
            "attempt": self.attempt,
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
            self.queue.enqueue(job.id, match_id, job.configuration)
            return self.repository.add(job)

    def get(self, job_id: str) -> AnalysisJob:
        job = self.repository.get(job_id)
        if job is None:
            raise JobNotFoundError(f"Analysis job '{job_id}' was not found")
        return job

    def retry(self, job_id: str) -> AnalysisJob:
        job = self.get(job_id)
        job.retry()
        self.queue.enqueue(job.id, job.match_id, job.configuration)
        return job

    def cancel(self, job_id: str) -> AnalysisJob:
        job = self.get(job_id)
        job.cancel()
        return job

    def fail(self, job_id: str, code: str, message: str, retryable: bool = True) -> AnalysisJob:
        job = self.get(job_id)
        job.fail(code, message, retryable)
        return job
