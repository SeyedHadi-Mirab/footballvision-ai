"""Computer-vision stages for football video analysis."""

from footballvision_cv.detector import DetectorConfig, YoloDetector
from footballvision_cv.models import (
    BoundingBox,
    Detection,
    DetectionArtifact,
    FrameDetections,
    ObjectClass,
)
from footballvision_cv.regions import Region
from footballvision_cv.team import TeamAssignment, TeamColorClassifier, TeamColorConfig
from footballvision_cv.tracker import ConfidenceTracker, IoUTracker, Tracker, TrackerConfig
from footballvision_cv.video import analyze_video

__all__ = [
    "BoundingBox",
    "ConfidenceTracker",
    "Detection",
    "DetectionArtifact",
    "DetectorConfig",
    "FrameDetections",
    "IoUTracker",
    "ObjectClass",
    "Region",
    "TrackerConfig",
    "Tracker",
    "TeamAssignment",
    "TeamColorClassifier",
    "TeamColorConfig",
    "YoloDetector",
    "analyze_video",
]
