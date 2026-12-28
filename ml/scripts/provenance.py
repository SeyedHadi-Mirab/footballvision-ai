"""Shared hashing and environment-version helpers for ML artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
from pathlib import Path

DEPENDENCY_DISTRIBUTIONS = (
    "Pillow",
    "numpy",
    "opencv-python",
    "PyYAML",
    "torch",
    "torchvision",
    "ultralytics",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for distribution in DEPENDENCY_DISTRIBUTIONS:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions
