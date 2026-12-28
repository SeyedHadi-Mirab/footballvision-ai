"""Durable local job execution for the existing CV pipeline."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from footballvision.infrastructure.repositories import SqliteMatchRepository
from footballvision.jobs.service import JobStatus, SqliteJobRepository
from footballvision_cv.detector import DetectorConfig, YoloDetector
from footballvision_cv.regions import Region
from footballvision_cv.team import TeamColorClassifier
from footballvision_cv.tracker import ConfidenceTracker, IoUTracker, Tracker, TrackerConfig
from footballvision_cv.transcode import (
    VideoTranscodeCancelledError,
    browser_video_path,
    transcode_to_browser_mp4,
)
from footballvision_cv.video import AnalysisCancelledError, analyze_video


def run_one_job(database_path: Path, analysis_root: Path) -> bool:
    jobs = SqliteJobRepository(database_path)
    job = jobs.claim_next()
    if job is None:
        return False
    matches = SqliteMatchRepository(database_path)
    match = matches.get(job.match_id)
    if match is None:
        jobs.finish(
            job.id,
            JobStatus.FAILED,
            error_code="match_missing",
            error_message="The source match record no longer exists.",
        )
        return True

    started = time.perf_counter()
    work_dir = analysis_root / ".working" / f"{job.id}-attempt-{job.attempt}"
    final_dir = analysis_root / "matches" / match.id / "runs" / job.id / f"attempt-{job.attempt}"
    annotated_source = work_dir / "annotated.mp4"
    browser_video = browser_video_path(annotated_source)
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        configuration = _configuration(job.configuration)
        detector = YoloDetector(configuration["detector"])
        tracker = configuration["tracker"]
        team_classifier = TeamColorClassifier()
        _reset_peak_gpu_memory(detector.device)

        def progress(processed: int, total: int) -> None:
            jobs.update_progress(job.id, processed, total)

        last_cancel_check = 0.0
        cancellation_observed = False

        def cancelled() -> bool:
            nonlocal last_cancel_check, cancellation_observed
            now = time.monotonic()
            if now - last_cancel_check >= 0.5:
                current = jobs.get(job.id)
                cancellation_observed = (
                    current is None
                    or current.attempt != job.attempt
                    or current.status == JobStatus.CANCELLED
                )
                last_cancel_check = now
            return cancellation_observed

        artifact = analyze_video(
            match.storage_path,
            annotated_source,
            detector,
            tracker,
            results_jsonl_path=work_dir / "tracking.jsonl",
            raw_results_jsonl_path=work_dir / "detections.jsonl",
            retain_frames=False,
            progress_callback=progress,
            cancel_requested=cancelled,
            team_classifier=team_classifier,
            team_assignments_json_path=work_dir / "teams.json",
        )
        if cancelled():
            raise AnalysisCancelledError("analysis cancellation requested")

        transcode_started = time.perf_counter()
        transcode_to_browser_mp4(
            annotated_source,
            browser_video,
            cancel_requested=cancelled,
        )
        transcode_seconds = time.perf_counter() - transcode_started
        if cancelled():
            raise AnalysisCancelledError("analysis cancellation requested")
        annotated_source.unlink()

        gpu_peak_mib = _peak_gpu_memory_mib(configuration["detector"].device)
        summary = artifact.as_dict()
        summary["run"] = {
            "job_id": job.id,
            "run_id": job.run_id,
            "attempt": job.attempt,
            "processing_seconds": time.perf_counter() - started,
            "peak_gpu_memory_mib": gpu_peak_mib,
            "browser_video_transcode_seconds": transcode_seconds,
            "raw_detections_artifact": "detections.jsonl",
            "tracking_artifact": "tracking.jsonl",
        }
        summary["browser_video"] = {
            "artifact": browser_video.name,
            "codec": "H.264/AVC",
            "pixel_format": "yuv420p",
            "ffmpeg": "imageio-ffmpeg bundled executable",
        }
        summary["configuration"] = job.configuration
        (work_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        if final_dir.exists():
            shutil.rmtree(final_dir)
        shutil.move(str(work_dir), str(final_dir))

        def relative(filename: str) -> str:
            return str((final_dir / filename).relative_to(analysis_root))

        jobs.finish(
            job.id,
            JobStatus.SUCCEEDED,
            artifacts={
                "annotated_video": relative(browser_video.name),
                "raw_detections": relative("detections.jsonl"),
                "tracking": relative("tracking.jsonl"),
                "team_assignments": relative("teams.json"),
                "summary": relative("summary.json"),
            },
            processed_frames=artifact.processed_frame_count or 0,
            total_frames=artifact.processed_frame_count or 0,
            attempt=job.attempt,
        )
    except (AnalysisCancelledError, VideoTranscodeCancelledError):
        shutil.rmtree(work_dir, ignore_errors=True)
        current = jobs.get(job.id)
        if (
            current is not None
            and current.attempt == job.attempt
            and current.status != JobStatus.CANCELLED
        ):
            jobs.finish(job.id, JobStatus.CANCELLED, attempt=job.attempt)
    except Exception as error:
        shutil.rmtree(work_dir, ignore_errors=True)
        jobs.finish(
            job.id,
            JobStatus.FAILED,
            error_code="processing_failed",
            error_message=str(error)[:2000] or type(error).__name__,
            attempt=job.attempt,
        )
    return True


def _configuration(values: dict[str, object]) -> dict[str, Any]:
    mode = str(values.get("mode", "crop"))
    raw_region = values.get("region", {"left": 0, "top": 272, "right": 1918, "bottom": 946})
    region: Region | None = None
    if mode != "full":
        if isinstance(raw_region, dict):
            region = Region(
                int(raw_region["left"]),
                int(raw_region["top"]),
                int(raw_region["right"]),
                int(raw_region["bottom"]),
            )
        elif isinstance(raw_region, (list, tuple)) and len(raw_region) == 4:
            region = Region(*(int(item) for item in raw_region))
        else:
            raise ValueError("region must provide left, top, right and bottom coordinates")

    class_thresholds = values.get("class_confidence_thresholds", {})
    if not isinstance(class_thresholds, dict):
        raise ValueError("class_confidence_thresholds must be an object")
    thresholds = {str(key): float(value) for key, value in class_thresholds.items()}
    if "ball" not in thresholds:
        thresholds["ball"] = _number_setting(values, "ball_confidence_threshold", 0.10)
    device = str(values.get("device", "cuda:0"))
    detector = DetectorConfig(
        mode=mode,
        region=region,
        tile_width=_integer_setting(values, "tile_width", 768),
        tile_height=_integer_setting(values, "tile_height", 384),
        overlap=_number_setting(values, "overlap", 0.25),
        nms_iou=_number_setting(values, "nms_iou", 0.5),
        weights=str(values.get("weights", "yolo11n.pt")),
        confidence_threshold=_number_setting(values, "confidence_threshold", 0.25),
        class_confidence_thresholds=thresholds,
        image_size=_integer_setting(values, "image_size", 1280),
        device=device,
        model_version=str(values.get("model_version", "unspecified")),
    )
    tracker_config = TrackerConfig(
        max_age=_integer_setting(values, "max_track_age", 8),
        min_iou=_number_setting(values, "min_track_iou", 0.05),
        max_center_distance_px=_number_setting(values, "max_center_distance_px", 180),
    )
    tracker_name = str(values.get("tracker", "iou"))
    tracker: Tracker
    if tracker_name == "confidence":
        tracker = ConfidenceTracker(
            tracker_config,
            high_confidence=_number_setting(values, "tracker_high_confidence", 0.5),
            low_confidence=_number_setting(values, "tracker_low_confidence", 0.25),
        )
    elif tracker_name == "iou":
        tracker = IoUTracker(tracker_config)
    else:
        raise ValueError("tracker must be 'iou' or 'confidence'")
    return {"detector": detector, "tracker": tracker}


def _integer_setting(values: dict[str, object], key: str, default: int) -> int:
    value = values.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    return value


def _number_setting(values: dict[str, object], key: str, default: float) -> float:
    value = values.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    return float(value)


def _peak_gpu_memory_mib(device: str) -> float | None:
    if not device.startswith("cuda"):
        return None
    try:
        import torch

        return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
    except (ImportError, RuntimeError):
        return None


def _reset_peak_gpu_memory(device: str) -> None:
    if not device.startswith("cuda"):
        return
    try:
        import torch

        torch.cuda.reset_peak_memory_stats(device)
    except (ImportError, RuntimeError):
        return
