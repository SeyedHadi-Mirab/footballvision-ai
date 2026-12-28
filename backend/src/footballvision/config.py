import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    max_upload_bytes: int = 2 * 1024 * 1024 * 1024
    local_storage_root: Path = Path(".data/uploads")
    database_path: Path = Path(".data/footballvision.sqlite3")
    analysis_root: Path = Path(".data/analysis")

    @classmethod
    def from_environment(cls) -> "AppConfig":
        max_upload_bytes = int(
            os.getenv("FOOTBALLVISION_MAX_UPLOAD_BYTES", str(cls.max_upload_bytes))
        )
        return cls(
            max_upload_bytes=max_upload_bytes,
            local_storage_root=Path(
                os.getenv("FOOTBALLVISION_LOCAL_STORAGE_ROOT", str(cls.local_storage_root))
            ),
            database_path=Path(os.getenv("FOOTBALLVISION_DATABASE_PATH", str(cls.database_path))),
            analysis_root=Path(os.getenv("FOOTBALLVISION_ANALYSIS_ROOT", str(cls.analysis_root))),
        )
