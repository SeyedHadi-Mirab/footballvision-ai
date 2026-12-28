from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import pytest
from footballvision_cv.transcode import browser_video_path, transcode_to_browser_mp4


def test_transcode_creates_h264_yuv420p_mp4_and_preserves_source(tmp_path: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    source = tmp_path / "annotated.mp4"
    create_source = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:r=5:d=1",
            "-c:v",
            "mpeg4",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert create_source.returncode == 0, create_source.stderr
    source_bytes = source.read_bytes()

    destination = transcode_to_browser_mp4(source)

    assert destination == browser_video_path(source)
    assert destination.is_file()
    assert source.read_bytes() == source_bytes
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(destination), "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert "Video: h264" in probe.stderr
    assert "yuv420p" in probe.stderr
    assert "Duration:" in probe.stderr


def test_transcode_does_not_replace_an_existing_browser_artifact(tmp_path: Path) -> None:
    source = tmp_path / "annotated.mp4"
    destination = browser_video_path(source)
    source.write_bytes(b"source video bytes")
    destination.write_bytes(b"existing browser video bytes")

    with pytest.raises(FileExistsError, match="browser video already exists"):
        transcode_to_browser_mp4(source)

    assert source.read_bytes() == b"source video bytes"
    assert destination.read_bytes() == b"existing browser video bytes"
