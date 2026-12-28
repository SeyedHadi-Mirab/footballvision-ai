"""Small local SQLite adapter used by the API and worker processes."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from threading import Lock

_initialized_paths: set[Path] = set()
_initialization_lock = Lock()


def connect(path: Path) -> sqlite3.Connection:
    resolved_path = path.resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(resolved_path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    if resolved_path not in _initialized_paths:
        with _initialization_lock:
            if resolved_path not in _initialized_paths:
                connection.execute("PRAGMA journal_mode=WAL")
                initialize(connection)
                _initialized_paths.add(resolved_path)
    return connection


def initialize(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS matches (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            content_type TEXT NOT NULL,
            media_format TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            storage_path TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS analysis_jobs (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL UNIQUE,
            match_id TEXT NOT NULL REFERENCES matches(id),
            configuration TEXT NOT NULL,
            status TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            error_code TEXT,
            error_message TEXT,
            retryable INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            processed_frames INTEGER NOT NULL DEFAULT 0,
            total_frames INTEGER NOT NULL DEFAULT 0,
            artifacts TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX IF NOT EXISTS jobs_by_match ON analysis_jobs(match_id, created_at DESC);
        CREATE TABLE IF NOT EXISTS queued_jobs (
            job_id TEXT PRIMARY KEY REFERENCES analysis_jobs(id) ON DELETE CASCADE,
            enqueued_at TEXT NOT NULL
        );
        """
    )
    connection.commit()
