"""Browser-compatible H.264 MP4 conversion for annotated video artifacts."""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path


def browser_video_path(source_path: str | Path) -> Path:
    """Return the non-destructive sibling path used for browser-ready output."""
    source = Path(source_path)
    return source.with_name(f"{source.stem}.browser{source.suffix or '.mp4'}")


def transcode_to_browser_mp4(
    source_path: str | Path,
    destination_path: str | Path | None = None,
    *,
    ffmpeg_executable: str | Path | None = None,
    cancel_requested: Callable[[], bool] | None = None,
) -> Path:
    """Encode a video-only H.264 MP4 without changing or replacing its source.

    FFmpeg writes to a uniquely named temporary MP4 beside the destination. A
    successful conversion is atomically moved into place, so failed encodes do
    not damage an existing artifact.
    """
    source = Path(source_path).resolve()
    destination = (
        Path(destination_path).resolve()
        if destination_path is not None
        else browser_video_path(source).resolve()
    )
    if source == destination:
        raise ValueError("source and destination video paths must be different")
    if not source.is_file():
        raise FileNotFoundError(f"source video does not exist: {source}")
    if source.stat().st_size == 0:
        raise ValueError(f"source video is empty: {source}")
    if destination.exists():
        raise FileExistsError(f"browser video already exists: {destination}")
    if destination.suffix.lower() != ".mp4":
        raise ValueError("browser-compatible output must use the .mp4 extension")

    destination.parent.mkdir(parents=True, exist_ok=True)
    executable = str(ffmpeg_executable or _default_ffmpeg_executable())
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=".tmp.mp4",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)

    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-tag:v",
        "avc1",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        result = _run_ffmpeg(command, cancel_requested)
        if result.returncode != 0:
            detail = result.stderr.strip() or f"FFmpeg exited with status {result.returncode}"
            raise RuntimeError(f"H.264 MP4 conversion failed: {detail[-2000:]}")
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("FFmpeg completed without writing a browser video")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _run_ffmpeg(
    command: list[str],
    cancel_requested: Callable[[], bool] | None,
) -> subprocess.CompletedProcess[str]:
    with subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    ) as process:
        if cancel_requested is None:
            _, stderr = process.communicate()
        else:
            while True:
                try:
                    _, stderr = process.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired as error:
                    if cancel_requested():
                        process.terminate()
                        try:
                            _, stderr = process.communicate(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            _, stderr = process.communicate()
                        raise VideoTranscodeCancelledError(
                            "H.264 MP4 conversion cancelled"
                        ) from error
        return subprocess.CompletedProcess(
            command,
            process.returncode,
            stdout=None,
            stderr=stderr or "",
        )


class VideoTranscodeCancelledError(RuntimeError):
    """Raised when a worker cancels an active video conversion."""


def _default_ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]
    except ImportError as error:
        raise RuntimeError(
            "H.264 output requires the declared 'imageio-ffmpeg' project dependency"
        ) from error
    return imageio_ffmpeg.get_ffmpeg_exe()
