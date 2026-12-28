"""Video processing and annotated output for detector and tracker stages."""

from __future__ import annotations

import json
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, TextIO

from footballvision_cv.models import DetectionArtifact, FrameDetections, ObjectClass
from footballvision_cv.team import TeamColorClassifier
from footballvision_cv.tracker import Tracker


class AnalysisCancelledError(RuntimeError):
    """Raised when a worker observes a persisted cancellation request."""


class Detector(Protocol):
    def detect(self, frame: object, frame_index: int, timestamp_ms: float) -> FrameDetections: ...

    def provenance(self) -> dict[str, Any]: ...


def analyze_video(
    input_path: str | Path,
    annotated_video_path: str | Path,
    detector: Detector,
    tracker: Tracker,
    results_json_path: str | Path | None = None,
    results_jsonl_path: str | Path | None = None,
    retain_frames: bool = True,
    raw_results_jsonl_path: str | Path | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_requested: Callable[[], bool] | None = None,
    team_classifier: TeamColorClassifier | None = None,
    team_assignments_json_path: str | Path | None = None,
) -> DetectionArtifact:
    """Analyze video sequentially, optionally streaming per-frame JSONL results.

    With JSONL output, set ``retain_frames=False`` to bound memory independently
    of video duration. A JSONL file without a final summary record is incomplete.
    """
    if results_json_path is not None and results_jsonl_path is not None:
        raise ValueError("choose either results_json_path or results_jsonl_path, not both")
    if not retain_frames and results_jsonl_path is None:
        raise ValueError("retain_frames=False requires results_jsonl_path")

    try:
        cv2 = import_module("cv2")
    except ImportError as error:
        raise RuntimeError(
            "video input/output requires the optional 'opencv-python-headless' package"
        ) from error

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"could not open input video: {input_path}")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("input video must report a positive FPS and frame dimensions")
        if expected_frame_count < 0:
            expected_frame_count = 0

        output_path = Path(annotated_video_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            capture.release()
            raise OSError(f"could not open annotated video output: {output_path}")

        frame_results: list[FrameDetections] = []
        frames_processed = 0
        detections_processed = 0
        inference_time_ms = 0.0
        stream: TextIO | None = None
        raw_stream: TextIO | None = None
        try:
            provenance = detector.provenance()
            if results_jsonl_path is not None:
                jsonl_path = Path(results_jsonl_path)
                jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                stream = jsonl_path.open("w", encoding="utf-8")
                _write_jsonl(
                    stream,
                    {
                        "type": "header",
                        "schema_version": "footballvision.detections.jsonl.v1",
                        "provenance": provenance,
                        "video": {
                            "fps": fps,
                            "frame_width": width,
                            "frame_height": height,
                        },
                        "tracking": tracker.provenance(),
                    },
                )
            if raw_results_jsonl_path is not None:
                raw_path = Path(raw_results_jsonl_path)
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_stream = raw_path.open("w", encoding="utf-8")
                _write_jsonl(
                    raw_stream,
                    {
                        "type": "header",
                        "schema_version": "footballvision.raw-detections.jsonl.v1",
                        "provenance": provenance,
                        "video": {"fps": fps, "frame_width": width, "frame_height": height},
                    },
                )
            frame_index = 0
            while True:
                if cancel_requested is not None and cancel_requested():
                    raise AnalysisCancelledError("analysis cancellation requested")
                succeeded, image = capture.read()
                if not succeeded:
                    if frame_index == 0:
                        raise ValueError(f"input video contains no readable frames: {input_path}")
                    if expected_frame_count and frame_index < expected_frame_count:
                        raise RuntimeError(
                            f"video decoding stopped at frame {frame_index}; "
                            f"metadata reports {expected_frame_count} frames"
                        )
                    break
                timestamp_ms = frame_index * 1000 / fps
                try:
                    detected = detector.detect(image, frame_index, timestamp_ms)
                    if cancel_requested is not None and cancel_requested():
                        raise AnalysisCancelledError("analysis cancellation requested")
                    tracked = tracker.update(detected)
                    if team_classifier is not None:
                        team_classifier.observe(image, tracked.detections)
                    _annotate(cv2, image, tracked)
                    writer.write(image)
                except AnalysisCancelledError:
                    raise
                except Exception as error:
                    raise RuntimeError(f"video processing failed at frame {frame_index}") from error
                frames_processed += 1
                detections_processed += len(tracked.detections)
                inference_time_ms += tracked.inference_time_ms
                if retain_frames:
                    frame_results.append(tracked)
                if stream is not None:
                    _write_jsonl(stream, {"type": "frame", **tracked.as_dict()})
                if raw_stream is not None:
                    _write_jsonl(raw_stream, {"type": "frame", **detected.as_dict()})
                if progress_callback is not None:
                    progress_callback(frames_processed, expected_frame_count)
                frame_index += 1
            if stream is not None:
                _write_jsonl(
                    stream,
                    {
                        "type": "summary",
                        "metrics": {
                            "frame_count": frames_processed,
                            "detection_count": detections_processed,
                            "total_inference_time_ms": inference_time_ms,
                        },
                    },
                )
            if raw_stream is not None:
                _write_jsonl(
                    raw_stream,
                    {
                        "type": "summary",
                        "metrics": {"frame_count": frames_processed},
                    },
                )
            if team_classifier is not None and team_assignments_json_path is not None:
                try:
                    assignments = team_classifier.calibrate()
                    team_result: dict[str, Any] = {
                        "status": "calibrated",
                        "provenance": team_classifier.provenance(),
                        "assignments": [
                            {
                                "track_id": assignment.track_id,
                                "team_id": assignment.team_id,
                                "confidence": assignment.confidence,
                                "source": assignment.source,
                            }
                            for assignment in assignments.values()
                        ],
                    }
                except ValueError as error:
                    team_result = {
                        "status": "unavailable",
                        "reason": str(error),
                        "provenance": team_classifier.provenance(),
                        "assignments": [],
                    }
                team_path = Path(team_assignments_json_path)
                team_path.parent.mkdir(parents=True, exist_ok=True)
                team_path.write_text(
                    json.dumps(team_result, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
        finally:
            if stream is not None:
                stream.close()
            if raw_stream is not None:
                raw_stream.close()
            writer.release()

        artifact = DetectionArtifact(
            model_name=str(provenance["model_name"]),
            model_version=str(provenance["model_version"]),
            weights=str(provenance["weights"]),
            device=str(provenance["device"]),
            confidence_threshold=float(provenance["confidence_threshold"]),
            class_confidence_thresholds={
                str(key): float(value)
                for key, value in provenance["class_confidence_thresholds"].items()
            },
            image_size=int(provenance["image_size"]),
            class_map={str(key): str(value) for key, value in provenance["class_map"].items()},
            inference=provenance.get("inference"),
            tracker_config=tracker.provenance(),
            fps=fps,
            frame_width=width,
            frame_height=height,
            frames=tuple(frame_results),
            processed_frame_count=frames_processed,
            processed_detection_count=detections_processed,
            processed_inference_time_ms=inference_time_ms,
        )
        if results_json_path is not None:
            artifact.write_json(results_json_path)
        return artifact
    finally:
        capture.release()


def _write_jsonl(stream: TextIO, record: dict[str, Any]) -> None:
    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")))
    stream.write("\n")


def _annotate(cv2: Any, frame: Any, detections: FrameDetections) -> None:
    colors = {
        ObjectClass.PLAYER: (0, 220, 0),
        ObjectClass.REFEREE: (0, 165, 255),
        ObjectClass.BALL: (0, 0, 255),
    }
    for detection in detections.detections:
        box = detection.box
        color = colors[detection.object_class]
        cv2.rectangle(
            frame,
            (round(box.x_min), round(box.y_min)),
            (round(box.x_max), round(box.y_max)),
            color,
            2,
        )
        label = f"{detection.object_class.value} {detection.confidence:.2f}"
        if detection.track_id is not None:
            label += f" ID:{detection.track_id}"
        cv2.putText(
            frame,
            label,
            (round(box.x_min), max(0, round(box.y_min) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
