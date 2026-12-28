from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from footballvision.infrastructure.job_queue import SqliteJobQueue
from footballvision.infrastructure.repositories import SqliteMatchRepository
from footballvision.jobs.service import JobService, JobStatus, SqliteJobRepository
from footballvision.matches.service import Match
from footballvision_worker import runtime


def test_worker_persists_browser_mp4_after_inference_without_raw_intermediate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database = tmp_path / "metadata.sqlite3"
    source_video = tmp_path / "match.mp4"
    source_video.write_bytes(b"video input is not opened by this smoke test")
    matches = SqliteMatchRepository(database)
    match = matches.add(
        Match(
            title="Worker smoke",
            original_filename="match.mp4",
            content_type="video/mp4",
            media_format="mp4",
            size_bytes=source_video.stat().st_size,
            storage_path=str(source_video),
        )
    )
    jobs = SqliteJobRepository(database)
    service = JobService(jobs, SqliteJobQueue(database), matches)
    job = service.create(
        match.id,
        {"mode": "full", "device": "cpu", "weights": "mock.pt", "tracker": "iou"},
    )

    class FakeDetector:
        device = "cpu"

    def fake_analyze_video(
        _input_path: str | Path,
        output_path: str | Path,
        _detector: object,
        _tracker: object,
        **kwargs: object,
    ) -> SimpleNamespace:
        Path(output_path).write_bytes(b"mpeg4 intermediate")
        progress = kwargs["progress_callback"]
        assert callable(progress)
        progress(3, 3)
        return SimpleNamespace(
            processed_frame_count=3,
            as_dict=lambda: {
                "metrics": {"frame_count": 3, "detection_count": 4},
                "video": {"fps": 30.0, "frame_width": 64, "frame_height": 36},
            },
        )

    def fake_transcode(
        source_path: str | Path,
        destination_path: str | Path,
        *,
        cancel_requested: object,
    ) -> Path:
        source = Path(source_path)
        destination = Path(destination_path)
        assert source.read_bytes() == b"mpeg4 intermediate"
        assert callable(cancel_requested)
        destination.write_bytes(b"h264 browser video")
        return destination

    monkeypatch.setattr(runtime, "YoloDetector", lambda _config: FakeDetector())
    monkeypatch.setattr(runtime, "analyze_video", fake_analyze_video)
    monkeypatch.setattr(runtime, "transcode_to_browser_mp4", fake_transcode)

    assert runtime.run_one_job(database, tmp_path / "analysis")

    completed = jobs.get(job.id)
    assert completed is not None
    assert completed.status == JobStatus.SUCCEEDED
    assert completed.processed_frames == completed.total_frames == 3
    result_dir = tmp_path / "analysis" / "matches" / match.id / "runs" / job.id / "attempt-1"
    assert (result_dir / "annotated.browser.mp4").read_bytes() == b"h264 browser video"
    assert not (result_dir / "annotated.mp4").exists()
    summary = (result_dir / "summary.json").read_text(encoding="utf-8")
    assert '"codec": "H.264/AVC"' in summary
    assert completed.artifacts["annotated_video"].endswith("annotated.browser.mp4")
