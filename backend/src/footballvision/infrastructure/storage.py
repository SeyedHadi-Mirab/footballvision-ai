from __future__ import annotations

import asyncio
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4


class StorageError(Exception):
    pass


class ObjectStorage:
    async def save(self, match_id: str, filename: str, source: BinaryIO) -> str:
        raise NotImplementedError


class LocalFilesystemStorage(ObjectStorage):
    def __init__(self, root: Path) -> None:
        self.root = root

    async def save(self, match_id: str, filename: str, source: BinaryIO) -> str:
        return await asyncio.to_thread(self._save, match_id, filename, source)

    def _save(self, match_id: str, filename: str, source: BinaryIO) -> str:
        directory = self.root / match_id
        suffix = Path(filename).suffix
        destination = directory / f"original-{uuid4().hex}{suffix.lower()}"
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with temporary.open("wb") as target:
                source.seek(0)
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            temporary.replace(destination)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            raise StorageError("Could not store the uploaded video") from exc
        return str(destination)
