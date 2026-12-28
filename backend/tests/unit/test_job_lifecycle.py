from concurrent.futures import ThreadPoolExecutor

from footballvision.infrastructure.job_queue import InMemoryJobQueue
from footballvision.infrastructure.repositories import InMemoryMatchRepository
from footballvision.jobs.service import (
    InMemoryJobRepository,
    InvalidJobTransitionError,
    JobService,
)
from footballvision.matches.service import Match


def make_match() -> Match:
    return Match(
        title="Test",
        original_filename="test.mp4",
        content_type="video/mp4",
        media_format="mp4",
        size_bytes=100,
        storage_path="/tmp/test.mp4",
    )


def test_job_transitions_and_retry_semantics() -> None:
    matches = InMemoryMatchRepository()
    match = matches.add(make_match())
    jobs = InMemoryJobRepository()
    queue = InMemoryJobQueue()
    service = JobService(jobs, queue, matches)

    job = service.create(match.id, {"device": "cpu"})
    job.start()
    job.fail("decode_error", "Could not decode video")

    retried = service.retry(job.id)
    assert retried.status.value == "queued"
    assert retried.attempt == 2
    assert len(queue.submitted) == 2

    retried.start()
    retried.succeed()
    try:
        retried.cancel()
    except InvalidJobTransitionError:
        pass
    else:
        raise AssertionError("Succeeded jobs must not be cancellable")


def test_concurrent_run_id_creation_is_idempotent() -> None:
    matches = InMemoryMatchRepository()
    match = matches.add(make_match())
    jobs = InMemoryJobRepository()
    queue = InMemoryJobQueue()
    service = JobService(jobs, queue, matches)

    with ThreadPoolExecutor(max_workers=8) as executor:
        created = list(
            executor.map(
                lambda _: service.create(match.id, {"device": "cpu"}, run_id="run-1"),
                range(20),
            )
        )

    assert len({job.id for job in created}) == 1
    assert len(queue.submitted) == 1
