from pathlib import Path

from footballvision.infrastructure.job_queue import SqliteJobQueue
from footballvision.infrastructure.repositories import SqliteMatchRepository
from footballvision.jobs.service import JobService, JobStatus, SqliteJobRepository
from footballvision.matches.service import Match


def test_durable_queue_claims_and_persists_frame_progress(tmp_path: Path) -> None:
    database = tmp_path / "metadata.sqlite3"
    matches = SqliteMatchRepository(database)
    match = matches.add(
        Match(
            title="Local match",
            original_filename="match.mp4",
            content_type="video/mp4",
            media_format="mp4",
            size_bytes=100,
            storage_path=str(tmp_path / "match.mp4"),
        )
    )
    jobs = SqliteJobRepository(database)
    service = JobService(jobs, SqliteJobQueue(database), matches)
    queued = service.create(match.id, {"device": "cpu"})

    claimed = SqliteJobRepository(database).claim_next()
    assert claimed is not None
    assert claimed.id == queued.id
    assert claimed.status == JobStatus.RUNNING
    SqliteJobRepository(database).update_progress(claimed.id, 17, 200)

    restarted = SqliteJobRepository(database).get(claimed.id)
    assert restarted is not None
    assert restarted.processed_frames == 17
    assert restarted.to_response()["progress"] == {
        "processed_frames": 17,
        "total_frames": 200,
        "fraction": 0.085,
    }


def test_cancel_removes_queued_row_and_retry_publishes_next_attempt(tmp_path: Path) -> None:
    database = tmp_path / "metadata.sqlite3"
    matches = SqliteMatchRepository(database)
    match = matches.add(
        Match(
            title="Local match",
            original_filename="match.mp4",
            content_type="video/mp4",
            media_format="mp4",
            size_bytes=100,
            storage_path=str(tmp_path / "match.mp4"),
        )
    )
    queue = SqliteJobQueue(database)
    jobs = SqliteJobRepository(database)
    service = JobService(jobs, queue, matches)
    job = service.create(match.id, {"device": "cpu"})
    service.cancel(job.id)
    assert SqliteJobRepository(database).claim_next() is None
    retried = service.retry(job.id)
    assert retried.attempt == 2
    claimed = SqliteJobRepository(database).claim_next()
    assert claimed is not None
    assert claimed.attempt == 2


def test_worker_completion_cannot_overwrite_a_cancelled_job(tmp_path: Path) -> None:
    database = tmp_path / "metadata.sqlite3"
    matches = SqliteMatchRepository(database)
    match = matches.add(
        Match(
            title="Local match",
            original_filename="match.mp4",
            content_type="video/mp4",
            media_format="mp4",
            size_bytes=100,
            storage_path=str(tmp_path / "match.mp4"),
        )
    )
    jobs = SqliteJobRepository(database)
    service = JobService(jobs, SqliteJobQueue(database), matches)
    job = service.create(match.id, {"device": "cuda:0"})
    claimed = jobs.claim_next()
    assert claimed is not None
    assert claimed.id == job.id

    service.cancel(job.id)
    jobs.finish(
        job.id,
        JobStatus.FAILED,
        error_code="processing_failed",
        error_message="A late worker error",
        attempt=job.attempt,
    )

    persisted = jobs.get(job.id)
    assert persisted is not None
    assert persisted.status == JobStatus.CANCELLED


def test_queue_reconciles_interrupted_enqueue_and_recovers_stale_worker(tmp_path: Path) -> None:
    database = tmp_path / "metadata.sqlite3"
    matches = SqliteMatchRepository(database)
    match = matches.add(
        Match(
            title="Local match",
            original_filename="match.mp4",
            content_type="video/mp4",
            media_format="mp4",
            size_bytes=100,
            storage_path=str(tmp_path / "match.mp4"),
        )
    )
    queue = SqliteJobQueue(database)
    jobs = SqliteJobRepository(database)
    job = JobService(jobs, queue, matches).create(match.id, {})
    queue.remove(job.id)
    queue.reconcile()

    claimed = jobs.claim_next()
    assert claimed is not None
    assert claimed.status == JobStatus.RUNNING
    assert jobs.recover_stale_running(stale_after_seconds=0) == 1
    recovered = jobs.get(job.id)
    assert recovered is not None
    assert recovered.status == JobStatus.QUEUED
    reclaimed = jobs.claim_next()
    assert reclaimed is not None
    assert reclaimed.status == JobStatus.RUNNING
