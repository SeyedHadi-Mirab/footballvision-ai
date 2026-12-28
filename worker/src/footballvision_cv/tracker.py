"""Deterministic IoU and motion-prediction multi-object tracker."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from footballvision_cv.models import BoundingBox, Detection, FrameDetections


@dataclass(frozen=True)
class TrackerConfig:
    max_age: int = 8
    min_iou: float = 0.05
    max_center_distance_px: float = 180.0

    def __post_init__(self) -> None:
        if self.max_age < 0:
            raise ValueError("max_age must be non-negative")
        if not math.isfinite(self.min_iou) or not 0 <= self.min_iou <= 1:
            raise ValueError("min_iou must be finite and between 0 and 1")
        if not math.isfinite(self.max_center_distance_px) or self.max_center_distance_px <= 0:
            raise ValueError("max_center_distance_px must be finite and positive")


class Tracker(Protocol):
    """Interface for interchangeable multi-object tracking implementations."""

    def update(self, frame: FrameDetections) -> FrameDetections: ...

    def provenance(self) -> dict[str, object]: ...


@dataclass
class _Track:
    detection: Detection
    frame_index: int
    velocity_x: float = 0.0
    velocity_y: float = 0.0

    def predicted_center(self, frame_index: int) -> tuple[float, float]:
        gap = frame_index - self.frame_index
        center_x, center_y = self.detection.box.center
        return (
            center_x + self.velocity_x * gap,
            center_y + self.velocity_y * gap,
        )


class IoUTracker:
    """Educational greedy IoU/motion baseline; not a production re-identification tracker."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: dict[int, _Track] = {}
        self._next_track_id = 1
        self._last_frame_index: int | None = None

    def provenance(self) -> dict[str, object]:
        return {
            "max_age": self.config.max_age,
            "min_iou": self.config.min_iou,
            "max_center_distance_px": self.config.max_center_distance_px,
        }

    def update(self, frame: FrameDetections) -> FrameDetections:
        if self._last_frame_index is not None and frame.frame_index <= self._last_frame_index:
            raise ValueError("tracker frames must have strictly increasing frame indices")

        pairs = self._candidate_pairs(frame)
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        assigned: dict[int, Detection] = {}

        for _, track_id, detection_index in sorted(
            pairs, key=lambda pair: (-pair[0], pair[1], pair[2])
        ):
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            track = self._tracks[track_id]
            detection = frame.detections[detection_index]
            assigned[detection_index] = self._with_track_id(detection, track_id)
            self._update_track(track, detection, frame.frame_index)
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        for detection_index, detection in enumerate(frame.detections):
            if detection_index in matched_detections:
                continue
            track_id = self._next_track_id
            self._next_track_id += 1
            tracked_detection = self._with_track_id(detection, track_id)
            self._tracks[track_id] = _Track(tracked_detection, frame.frame_index)
            assigned[detection_index] = tracked_detection

        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if frame.frame_index - track.frame_index > self.config.max_age + 1
        ]
        for track_id in expired:
            del self._tracks[track_id]

        self._last_frame_index = frame.frame_index
        return FrameDetections(
            frame_index=frame.frame_index,
            timestamp_ms=frame.timestamp_ms,
            detections=tuple(assigned[index] for index in range(len(frame.detections))),
            inference_time_ms=frame.inference_time_ms,
        )

    def _candidate_pairs(self, frame: FrameDetections) -> list[tuple[float, int, int]]:
        pairs: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            gap = frame.frame_index - track.frame_index
            if gap > self.config.max_age + 1:
                continue
            for detection_index, detection in enumerate(frame.detections):
                if detection.object_class != track.detection.object_class:
                    continue
                iou = _intersection_over_union(track.detection.box, detection.box)
                distance = _predicted_distance(track, detection.box, frame.frame_index)
                distance_gate = max(
                    self.config.max_center_distance_px,
                    (track.detection.box.diagonal + detection.box.diagonal) * 2,
                )
                if (iou <= 0 or iou < self.config.min_iou) and distance > distance_gate:
                    continue
                distance_score = 1 - min(distance / distance_gate, 1)
                pairs.append((iou + distance_score * 0.5, track_id, detection_index))
        return pairs

    @staticmethod
    def _with_track_id(detection: Detection, track_id: int) -> Detection:
        return Detection(
            object_class=detection.object_class,
            confidence=detection.confidence,
            box=detection.box,
            class_id=detection.class_id,
            track_id=track_id,
        )

    @staticmethod
    def _update_track(track: _Track, detection: Detection, frame_index: int) -> None:
        gap = frame_index - track.frame_index
        old_center_x, old_center_y = track.detection.box.center
        new_center_x, new_center_y = detection.box.center
        track.velocity_x = (new_center_x - old_center_x) / gap
        track.velocity_y = (new_center_y - old_center_y) / gap
        track.detection = detection
        track.frame_index = frame_index


class ConfidenceTracker(IoUTracker):
    """Two-pass confidence association inspired by ByteTrack.

    High confidence detections may start tracks. Lower confidence detections
    can continue unmatched tracks but cannot create identities. Association
    uses the existing IoU and center-motion gates without appearance features.
    """

    def __init__(
        self,
        config: TrackerConfig | None = None,
        high_confidence: float = 0.5,
        low_confidence: float = 0.1,
    ) -> None:
        super().__init__(config)
        if not math.isfinite(low_confidence) or not 0 <= low_confidence <= 1:
            raise ValueError("low_confidence must be finite and between 0 and 1")
        if not math.isfinite(high_confidence) or not low_confidence < high_confidence <= 1:
            raise ValueError("high_confidence must be greater than low_confidence and at most 1")
        self.low_confidence = low_confidence
        self.high_confidence = high_confidence

    def provenance(self) -> dict[str, object]:
        return {
            **super().provenance(),
            "algorithm": "two-pass-confidence-iou",
            "high_confidence": self.high_confidence,
            "low_confidence": self.low_confidence,
        }

    def update(self, frame: FrameDetections) -> FrameDetections:
        if self._last_frame_index is not None and frame.frame_index <= self._last_frame_index:
            raise ValueError("tracker frames must have strictly increasing frame indices")

        eligible = {
            index: detection
            for index, detection in enumerate(frame.detections)
            if detection.confidence >= self.low_confidence
        }
        high = {i: d for i, d in eligible.items() if d.confidence >= self.high_confidence}
        low = {i: d for i, d in eligible.items() if d.confidence < self.high_confidence}
        matched_tracks: set[int] = set()
        matched_indices: set[int] = set()
        assigned: dict[int, Detection] = {}

        self._associate(high, frame.frame_index, matched_tracks, matched_indices, assigned)
        self._associate(low, frame.frame_index, matched_tracks, matched_indices, assigned)

        for index, detection in high.items():
            if index in matched_indices:
                continue
            track_id = self._next_track_id
            self._next_track_id += 1
            tracked = self._with_track_id(detection, track_id)
            self._tracks[track_id] = _Track(tracked, frame.frame_index)
            assigned[index] = tracked

        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if frame.frame_index - track.frame_index > self.config.max_age + 1
        ]
        for track_id in expired:
            del self._tracks[track_id]

        self._last_frame_index = frame.frame_index
        return FrameDetections(
            frame.frame_index,
            frame.timestamp_ms,
            tuple(assigned[index] for index in sorted(assigned)),
            frame.inference_time_ms,
        )

    def _associate(
        self,
        detections: dict[int, Detection],
        frame_index: int,
        matched_tracks: set[int],
        matched_indices: set[int],
        assigned: dict[int, Detection],
    ) -> None:
        pairs: list[tuple[float, int, int]] = []
        for track_id, track in self._tracks.items():
            if (
                track_id in matched_tracks
                or frame_index - track.frame_index > self.config.max_age + 1
            ):
                continue
            for index, detection in detections.items():
                if detection.object_class != track.detection.object_class:
                    continue
                iou = _intersection_over_union(track.detection.box, detection.box)
                distance = _predicted_distance(track, detection.box, frame_index)
                distance_gate = self.config.max_center_distance_px
                if (iou <= 0 or iou < self.config.min_iou) and distance > distance_gate:
                    continue
                pairs.append((iou + 0.5 * (1 - min(distance / distance_gate, 1)), track_id, index))

        for _, track_id, index in sorted(pairs, key=lambda pair: (-pair[0], pair[1], pair[2])):
            if track_id in matched_tracks or index in matched_indices:
                continue
            detection = detections[index]
            assigned[index] = self._with_track_id(detection, track_id)
            self._update_track(self._tracks[track_id], detection, frame_index)
            matched_tracks.add(track_id)
            matched_indices.add(index)


def _predicted_distance(track: _Track, box: BoundingBox, frame_index: int) -> float:
    predicted_x, predicted_y = track.predicted_center(frame_index)
    center_x, center_y = box.center
    return math.hypot(predicted_x - center_x, predicted_y - center_y)


def _intersection_over_union(left: BoundingBox, right: BoundingBox) -> float:
    intersection_width = max(0.0, min(left.x_max, right.x_max) - max(left.x_min, right.x_min))
    intersection_height = max(0.0, min(left.y_max, right.y_max) - max(left.y_min, right.y_min))
    intersection = intersection_width * intersection_height
    union = (
        (left.x_max - left.x_min) * (left.y_max - left.y_min)
        + (right.x_max - right.x_min) * (right.y_max - right.y_min)
        - intersection
    )
    return intersection / union if union else 0.0
