"""Match-level jersey-color grouping with explicit track corrections."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from footballvision_cv.models import Detection, ObjectClass

TeamId = Literal["team_a", "team_b"]
ColorFeature = tuple[float, float, float]


@dataclass(frozen=True)
class TeamAssignment:
    track_id: int
    team_id: TeamId
    confidence: float
    source: Literal["color", "manual"]


@dataclass(frozen=True)
class TeamColorConfig:
    minimum_centroid_distance: float = 0.08
    minimum_confidence: float = 0.08
    iterations: int = 30

    def __post_init__(self) -> None:
        if not math.isfinite(self.minimum_centroid_distance) or not (
            0 < self.minimum_centroid_distance <= 1
        ):
            raise ValueError("minimum_centroid_distance must be in (0, 1]")
        if not math.isfinite(self.minimum_confidence) or not 0 <= self.minimum_confidence <= 1:
            raise ValueError("minimum_confidence must be between 0 and 1")
        if self.iterations < 1:
            raise ValueError("iterations must be positive")


class TeamColorClassifier:
    """Cluster track-level upper-body colors into two match-relative teams.

    This is a lightweight baseline for review. It does not infer a player's
    team from position, and manual track corrections take precedence.
    """

    TEAM_IDS: tuple[TeamId, TeamId] = ("team_a", "team_b")

    def __init__(self, config: TeamColorConfig | None = None) -> None:
        self.config = config or TeamColorConfig()
        self._features: dict[int, list[ColorFeature]] = {}
        self._centroids: tuple[ColorFeature, ColorFeature] | None = None
        self._manual: dict[int, TeamId] = {}
        self._assignments: dict[int, TeamAssignment] = {}

    def observe(self, frame: Any, detections: tuple[Detection, ...]) -> None:
        """Collect one robust torso-color sample for each visible tracked player."""
        for detection in detections:
            if detection.object_class != ObjectClass.PLAYER or detection.track_id is None:
                continue
            feature = _torso_chromaticity(frame, detection)
            if feature is not None:
                self._features.setdefault(detection.track_id, []).append(feature)

    def calibrate(self) -> dict[int, TeamAssignment]:
        """Fit deterministic two-cluster k-means over each track's mean color."""
        tracks = {track_id: _mean(rows) for track_id, rows in self._features.items()}
        if len(tracks) < 2:
            raise ValueError("at least two tracked players are required for team calibration")
        first, second = _farthest_pair(list(tracks.values()))
        if _distance(first, second) < self.config.minimum_centroid_distance:
            raise ValueError("observed player colors do not separate into two teams")

        for _ in range(self.config.iterations):
            groups: tuple[list[ColorFeature], list[ColorFeature]] = ([], [])
            for feature in tracks.values():
                group = int(_distance(feature, second) < _distance(feature, first))
                groups[group].append(feature)
            if not all(groups):
                raise ValueError("team color calibration produced an empty team")
            updated = (_mean(groups[0]), _mean(groups[1]))
            if max(_distance(updated[i], (first, second)[i]) for i in range(2)) < 1e-8:
                first, second = updated
                break
            first, second = updated

        if _distance(first, second) < self.config.minimum_centroid_distance:
            raise ValueError("observed player colors do not separate into two teams")
        ordered = tuple(sorted((first, second)))
        self._centroids = (ordered[0], ordered[1])
        self._assignments = {}
        for track_id, feature in tracks.items():
            distances = tuple(_distance(feature, center) for center in self._centroids)
            confidence = abs(distances[0] - distances[1]) / max(sum(distances), 1e-8)
            if confidence >= self.config.minimum_confidence:
                team_id = self.TEAM_IDS[int(distances[1] < distances[0])]
                self._assignments[track_id] = TeamAssignment(track_id, team_id, confidence, "color")
        for track_id, team_id in self._manual.items():
            self._assignments[track_id] = TeamAssignment(track_id, team_id, 1.0, "manual")
        return dict(self._assignments)

    def correct(self, track_id: int, team_id: TeamId) -> TeamAssignment:
        """Set or replace a reviewed assignment for one observed player track."""
        if track_id not in self._features:
            raise ValueError(f"unknown player track: {track_id}")
        if team_id not in self.TEAM_IDS:
            raise ValueError("team_id must be 'team_a' or 'team_b'")
        self._manual[track_id] = team_id
        assignment = TeamAssignment(track_id, team_id, 1.0, "manual")
        self._assignments[track_id] = assignment
        return assignment

    def provenance(self) -> dict[str, object]:
        return {
            "algorithm": "two-cluster-torso-chromaticity",
            "team_ids": list(self.TEAM_IDS),
            "minimum_confidence": self.config.minimum_confidence,
            "minimum_centroid_distance": self.config.minimum_centroid_distance,
            "iterations": self.config.iterations,
            "calibrated": self._centroids is not None,
            "track_count": len(self._features),
            "manual_corrections": len(self._manual),
        }


def _torso_chromaticity(frame: Any, detection: Detection) -> ColorFeature | None:
    height, width = frame.shape[:2]
    box = detection.box
    left = max(0, min(width, math.floor(box.x_min + (box.x_max - box.x_min) * 0.25)))
    right = max(0, min(width, math.ceil(box.x_min + (box.x_max - box.x_min) * 0.75)))
    top = max(0, min(height, math.floor(box.y_min + (box.y_max - box.y_min) * 0.15)))
    bottom = max(0, min(height, math.ceil(box.y_min + (box.y_max - box.y_min) * 0.5)))
    if left >= right or top >= bottom:
        return None
    step = max(1, min(right - left, bottom - top) // 12)
    samples: list[ColorFeature] = []
    for y in range(top, bottom, step):
        for x in range(left, right, step):
            pixel = frame[y, x]
            if len(pixel) < 3:
                continue
            blue, green, red = (float(pixel[i]) for i in range(3))
            total = blue + green + red
            if total > 1:
                samples.append((red / total, green / total, blue / total))
    if not samples:
        return None
    return (
        _median([sample[0] for sample in samples]),
        _median([sample[1] for sample in samples]),
        _median([sample[2] for sample in samples]),
    )


def _mean(values: list[ColorFeature]) -> ColorFeature:
    return (
        sum(value[0] for value in values) / len(values),
        sum(value[1] for value in values) / len(values),
        sum(value[2] for value in values) / len(values),
    )


def _distance(left: ColorFeature, right: ColorFeature) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _farthest_pair(values: list[ColorFeature]) -> tuple[ColorFeature, ColorFeature]:
    return max(
        ((left, right) for i, left in enumerate(values) for right in values[i + 1 :]),
        key=lambda pair: _distance(*pair),
    )


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
