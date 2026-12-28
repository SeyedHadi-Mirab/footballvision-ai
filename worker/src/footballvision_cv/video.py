"""Video processing and annotated output for detector and tracker stages."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from footballvision_cv.models import DetectionArtifact, FrameDetections, ObjectClass
from footballvision_cv.tracker import IoUTracker


class Detector(Protocol):
    def detect(self, frame: object, frame_index: int, timestamp_ms: float) -> FrameDetections: ...

    def provenance(self) -> dict[str, Any]: ...


def analyze_video(
    input_path: str | Path,
    annotated_video_path: str | Path,
    detector: Detector,
    tracker: IoUTracker,
    results_json_path: str | Path | None = None,
) -> DetectionArtifact:
    """Analyze a video sequentially, writing an annotated copy and optional JSON results."""
    try:
        import cv2  # type: ignore[import-not-found]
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
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("input video must report a positive FPS and frame dimensions")

        output_path = Path(annotated_video_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise OSError(f"could not open annotated video output: {output_path}")

        frame_results: list[FrameDetections] = []
        try:
            frame_index = 0
            while True:
                succeeded, image = capture.read()
                if not succeeded:
                    break
                timestamp_ms = frame_index * 1000 / fps
                detected = detector.detect(image, frame_index, timestamp_ms)
                tracked = tracker.update(detected)
                frame_results.append(tracked)
                _annotate(cv2, image, tracked)
                writer.write(image)
                frame_index += 1
        finally:
            writer.release()

        provenance = detector.provenance()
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
            tracker_config=tracker.provenance(),
            fps=fps,
            frame_width=width,
            frame_height=height,
            frames=tuple(frame_results),
        )
        if results_json_path is not None:
            artifact.write_json(results_json_path)
        return artifact
    finally:
        capture.release()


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
