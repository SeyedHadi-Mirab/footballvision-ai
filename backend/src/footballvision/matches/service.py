from __future__ import annotations

from datetime import UTC, datetime
from typing import BinaryIO, Protocol
from uuid import uuid4


class MatchNotFoundError(Exception):
    pass


class MatchRepository(Protocol):
    def add(self, match: Match) -> Match: ...
    def get(self, match_id: str) -> Match | None: ...
    def list(self) -> list[Match]: ...


class MatchStorage(Protocol):
    async def save(self, match_id: str, filename: str, source: BinaryIO) -> str: ...


class Match:
    def __init__(
        self,
        *,
        title: str | None,
        original_filename: str,
        content_type: str,
        media_format: str,
        size_bytes: int,
        storage_path: str,
        match_id: str | None = None,
        created_at: datetime | None = None,
    ) -> None:
        self.id = match_id or str(uuid4())
        self.title = title or original_filename
        self.original_filename = original_filename
        self.content_type = content_type
        self.media_format = media_format
        self.size_bytes = size_bytes
        self.storage_path = storage_path
        self.created_at = created_at or datetime.now(UTC)

    def to_response(self) -> dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "original_filename": self.original_filename,
            "content_type": self.content_type,
            "media_format": self.media_format,
            "size_bytes": self.size_bytes,
            "created_at": self.created_at.isoformat(),
        }


class MatchService:
    def __init__(
        self,
        repository: MatchRepository,
        storage: MatchStorage,
    ) -> None:
        self.repository = repository
        self.storage = storage

    async def create(
        self,
        *,
        title: str | None,
        original_filename: str,
        content_type: str,
        media_format: str,
        size_bytes: int,
        source: BinaryIO,
    ) -> Match:
        match = Match(
            title=title,
            original_filename=original_filename,
            content_type=content_type,
            media_format=media_format,
            size_bytes=size_bytes,
            storage_path="",
        )
        storage_path = await self.storage.save(match.id, original_filename, source)
        match.storage_path = storage_path
        return self.repository.add(match)

    def get(self, match_id: str) -> Match:
        match = self.repository.get(match_id)
        if match is None:
            raise MatchNotFoundError(f"Match '{match_id}' was not found")
        return match

    def list(self) -> list[Match]:
        return self.repository.list()
