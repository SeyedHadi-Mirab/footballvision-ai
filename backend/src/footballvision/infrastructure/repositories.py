from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from footballvision.infrastructure.database import connect
from footballvision.matches.service import Match, MatchRepository


class InMemoryMatchRepository(MatchRepository):
    def __init__(self) -> None:
        self._matches: dict[str, Match] = {}

    def add(self, match: Match) -> Match:
        self._matches[match.id] = match
        return match

    def get(self, match_id: str) -> Match | None:
        return self._matches.get(match_id)

    def list(self) -> list[Match]:
        return sorted(self._matches.values(), key=lambda match: match.created_at, reverse=True)


class SqliteMatchRepository(MatchRepository):
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        with connect(database_path):
            pass

    def add(self, match: Match) -> Match:
        with connect(self.database_path) as connection:
            connection.execute(
                """INSERT INTO matches
                (id, title, original_filename, content_type, media_format, size_bytes,
                 storage_path, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    match.id,
                    match.title,
                    match.original_filename,
                    match.content_type,
                    match.media_format,
                    match.size_bytes,
                    match.storage_path,
                    match.created_at.isoformat(),
                ),
            )
        return match

    def get(self, match_id: str) -> Match | None:
        with connect(self.database_path) as connection:
            row = connection.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
        return self._from_row(row) if row is not None else None

    def list(self) -> list[Match]:
        with connect(self.database_path) as connection:
            rows = connection.execute("SELECT * FROM matches ORDER BY created_at DESC").fetchall()
        return [self._from_row(row) for row in rows]

    @staticmethod
    def _from_row(row: sqlite3.Row) -> Match:
        return Match(
            title=row["title"],
            original_filename=row["original_filename"],
            content_type=row["content_type"],
            media_format=row["media_format"],
            size_bytes=row["size_bytes"],
            storage_path=row["storage_path"],
            match_id=row["id"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
