from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile


class UploadValidationError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ValidatedVideo:
    filename: str
    content_type: str
    media_format: str
    size_bytes: int


SUPPORTED_FORMATS = {
    ".mp4": ("mp4", {"video/mp4", "application/mp4"}),
    ".m4v": ("mp4", {"video/mp4", "video/x-m4v"}),
    ".mov": ("mov", {"video/quicktime"}),
    ".mkv": ("mkv", {"video/x-matroska", "application/x-matroska"}),
    ".webm": ("webm", {"video/webm"}),
    ".avi": ("avi", {"video/x-msvideo", "video/avi"}),
}


class VideoUploadValidator:
    def __init__(self, max_upload_bytes: int) -> None:
        self.max_upload_bytes = max_upload_bytes

    async def validate(self, upload: UploadFile) -> ValidatedVideo:
        if not upload.filename:
            raise UploadValidationError("missing_filename", "A video filename is required")

        suffix = Path(upload.filename).suffix.lower()
        if suffix not in SUPPORTED_FORMATS:
            raise UploadValidationError(
                "unsupported_format",
                f"Unsupported video format: {suffix or 'unknown'}",
            )

        media_format, allowed_types = SUPPORTED_FORMATS[suffix]
        content_type = (upload.content_type or "").split(";", 1)[0].lower()
        if content_type and content_type not in allowed_types:
            raise UploadValidationError(
                "unsupported_media_type",
                f"Content-Type '{content_type}' is not valid for {suffix}",
            )

        source = upload.file
        source.seek(0)
        header = source.read(4096)
        source.seek(0)
        if not self._has_valid_signature(header, suffix):
            raise UploadValidationError(
                "malformed_media",
                "The uploaded file is not valid for its declared video format",
            )

        size_bytes = 0
        source.seek(0)
        while chunk := source.read(1024 * 1024):
            size_bytes += len(chunk)
            if size_bytes > self.max_upload_bytes:
                raise UploadValidationError(
                    "upload_too_large",
                    f"Upload exceeds the configured limit of {self.max_upload_bytes} bytes",
                )
        source.seek(0)

        if size_bytes == 0:
            raise UploadValidationError("empty_upload", "The uploaded video is empty")

        return ValidatedVideo(
            filename=upload.filename,
            content_type=content_type or next(iter(allowed_types)),
            media_format=media_format,
            size_bytes=size_bytes,
        )

    @staticmethod
    def _has_valid_signature(header: bytes, suffix: str) -> bool:
        if suffix in {".mp4", ".m4v"}:
            return b"ftyp" in header[:32]
        if suffix == ".mov":
            quicktime_atoms = (
                b"ftyp",
                b"moov",
                b"mdat",
                b"wide",
                b"free",
                b"pnot",
                b"skip",
            )
            return any(atom in header[:4096] for atom in quicktime_atoms)
        if suffix in {".mkv", ".webm"}:
            return header.startswith(b"\x1a\x45\xdf\xa3")
        if suffix == ".avi":
            return header.startswith(b"RIFF") and header[8:12] == b"AVI "
        return False
