from __future__ import annotations

from typing import Protocol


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
