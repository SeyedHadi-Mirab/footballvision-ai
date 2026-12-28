"""Typed, serializable values shared by detection and tracking stages."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class ObjectClass(StrEnum):
    PLAYER = "player"
    REFEREE = "referee"
    BALL = "ball"


@dataclass(frozen=True)
class BoundingBox:
    """Pixel coordinates with an exclusive lower-right edge."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        coordinates = (self.x_min, self.y_min, self.x_max, self.y_max)
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("bounding-box coordinates must be finite")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("bounding-box maximum coordinates must exceed minimum coordinates")

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)

    @property
    def diagonal(self) -> float:
        return math.hypot(self.x_max - self.x_min, self.y_max - self.y_min)

    def as_dict(self) -> dict[str, float]:
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "x_max": self.x_max,
            "y_max": self.y_max,
        }


@dataclass(frozen=True)
class Detection:
    object_class: ObjectClass
    confidence: float
    box: BoundingBox
    class_id: int
    track_id: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be finite and between 0 and 1")
        if self.class_id < 0:
            raise ValueError("class_id must be non-negative")
        if self.track_id is not None and self.track_id < 0:
            raise ValueError("track_id must be non-negative")

    def as_dict(self) -> dict[str, Any]:
        return {
            "object_class": self.object_class.value,
            "confidence": self.confidence,
            "box": self.box.as_dict(),
            "class_id": self.class_id,
            "track_id": self.track_id,
        }


@dataclass(frozen=True)
class FrameDetections:
    frame_index: int
    timestamp_ms: float
    detections: tuple[Detection, ...] = ()
    inference_time_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if not math.isfinite(self.timestamp_ms) or self.timestamp_ms < 0:
            raise ValueError("timestamp_ms must be finite and non-negative")
        if not math.isfinite(self.inference_time_ms) or self.inference_time_ms < 0:
            raise ValueError("inference_time_ms must be finite and non-negative")

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_ms": self.timestamp_ms,
            "inference_time_ms": self.inference_time_ms,
            "detections": [detection.as_dict() for detection in self.detections],
        }


@dataclass(frozen=True)
class DetectionArtifact:
    """Versioned output and provenance for a single analyzed video."""

    model_name: str
    model_version: str
    weights: str
    device: str
    confidence_threshold: float
    class_confidence_thresholds: dict[str, float]
    image_size: int
    class_map: dict[str, str]
    tracker_config: dict[str, object]
    fps: float
    frame_width: int
    frame_height: int
    frames: tuple[FrameDetections, ...] = field(default_factory=tuple)
    schema_version: str = "footballvision.detections.v1"
    processed_frame_count: int | None = None
    processed_detection_count: int | None = None
    processed_inference_time_ms: float | None = None
    inference: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be finite and positive")
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("frame dimensions must be positive")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32")
        if not self.schema_version:
            raise ValueError("schema_version must not be empty")
        if self.processed_frame_count is not None and self.processed_frame_count < 0:
            raise ValueError("processed_frame_count must be non-negative")
        if self.processed_detection_count is not None and self.processed_detection_count < 0:
            raise ValueError("processed_detection_count must be non-negative")
        if self.processed_inference_time_ms is not None and (
            not math.isfinite(self.processed_inference_time_ms)
            or self.processed_inference_time_ms < 0
        ):
            raise ValueError("processed_inference_time_ms must be finite and non-negative")

    @property
    def total_inference_time_ms(self) -> float:
        if self.processed_inference_time_ms is not None:
            return self.processed_inference_time_ms
        return sum(frame.inference_time_ms for frame in self.frames)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provenance": {
                **({"inference": self.inference} if self.inference else {}),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "weights": self.weights,
                "device": self.device,
                "confidence_threshold": self.confidence_threshold,
                "class_confidence_thresholds": dict(self.class_confidence_thresholds),
                "image_size": self.image_size,
                "class_map": dict(self.class_map),
            },
            "tracking": dict(self.tracker_config),
            "video": {
                "fps": self.fps,
                "frame_width": self.frame_width,
                "frame_height": self.frame_height,
            },
            "metrics": {
                "frame_count": (
                    self.processed_frame_count
                    if self.processed_frame_count is not None
                    else len(self.frames)
                ),
                "detection_count": (
                    self.processed_detection_count
                    if self.processed_detection_count is not None
                    else sum(len(frame.detections) for frame in self.frames)
                ),
                "total_inference_time_ms": self.total_inference_time_ms,
            },
            "frames": [frame.as_dict() for frame in self.frames],
        }

    def write_json(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as artifact_file:
            json.dump(self.as_dict(), artifact_file, indent=2, allow_nan=False)
            artifact_file.write("\n")
