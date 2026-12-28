from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from footballvision_cv.detector import DetectorConfig, YoloDetector
from footballvision_cv.models import (
    BoundingBox,
    Detection,
    DetectionArtifact,
    FrameDetections,
    ObjectClass,
)
from footballvision_cv.tracker import IoUTracker, TrackerConfig
from footballvision_cv.video import analyze_video


class MockModel:
    names = {0: "person", 32: "sports ball"}

    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    def predict(self, **kwargs: object) -> list[object]:
        self.kwargs = kwargs
        boxes = SimpleNamespace(
            xyxy=[[10.0, 20.0, 50.0, 90.0], [60.0, 40.0, 64.0, 44.0]],
            conf=[0.6, 0.12],
            cls=[0, 32],
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


def test_yolo_detector_uses_configured_thresholds_and_preserves_frame_metadata() -> None:
    model = MockModel()
    detector = YoloDetector(
        DetectorConfig(
            confidence_threshold=0.5,
            class_confidence_thresholds={"ball": 0.1},
            image_size=1536,
            device="cpu",
            model_version="test-model",
        ),
        model=model,
    )

    frame = detector.detect(object(), frame_index=7, timestamp_ms=280.0)

    assert frame.frame_index == 7
    assert frame.timestamp_ms == 280.0
    assert frame.inference_time_ms >= 0
    assert [detection.object_class for detection in frame.detections] == [
        ObjectClass.PLAYER,
        ObjectClass.BALL,
    ]
    assert frame.detections[1].box == BoundingBox(60.0, 40.0, 64.0, 44.0)
    assert model.kwargs["conf"] == 0.1
    assert model.kwargs["device"] == "cpu"
    assert model.kwargs["imgsz"] == 1536


def test_tracker_keeps_ids_through_camera_motion_and_short_occlusion() -> None:
    tracker = IoUTracker(TrackerConfig(max_age=1, max_center_distance_px=40))
    player_first = _detection(ObjectClass.PLAYER, (10, 10, 30, 50))
    ball_first = _detection(ObjectClass.BALL, (100, 100, 104, 104))

    first = tracker.update(FrameDetections(0, 0.0, (player_first, ball_first)))
    moving_camera = tracker.update(
        FrameDetections(1, 40.0, (_detection(ObjectClass.PLAYER, (30, 10, 50, 50)),))
    )
    after_occlusion = tracker.update(
        FrameDetections(
            2,
            80.0,
            (
                _detection(ObjectClass.PLAYER, (50, 10, 70, 50)),
                _detection(ObjectClass.BALL, (140, 100, 144, 104)),
            ),
        )
    )

    assert first.detections[0].track_id == moving_camera.detections[0].track_id
    assert moving_camera.detections[0].track_id == after_occlusion.detections[0].track_id
    assert first.detections[1].track_id == after_occlusion.detections[1].track_id
    assert all(detection.track_id is not None for detection in after_occlusion.detections)


def test_detection_artifact_serializes_version_provenance_and_frame_results(
    tmp_path: Path,
) -> None:
    tracker = IoUTracker()
    frame = tracker.update(
        FrameDetections(
            frame_index=3,
            timestamp_ms=100.0,
            detections=(_detection(ObjectClass.BALL, (4, 5, 8, 9)),),
            inference_time_ms=12.5,
        )
    )
    model = MockModel()
    detector = YoloDetector(
        DetectorConfig(device="cpu", model_version="mock-v1", image_size=640),
        model=model,
    )

    artifact = DetectionArtifact(
        **detector.provenance(),
        tracker_config=tracker.provenance(),
        fps=25.0,
        frame_width=1920,
        frame_height=1080,
        frames=(frame,),
    )

    output = tmp_path / "detections.json"
    artifact.write_json(output)
    serialized = json.loads(output.read_text(encoding="utf-8"))

    assert serialized["schema_version"] == "footballvision.detections.v1"
    assert serialized["provenance"]["device"] == "cpu"
    assert serialized["provenance"]["model_version"] == "mock-v1"
    assert serialized["tracking"]["max_age"] == 8
    assert serialized["metrics"]["detection_count"] == 1
    assert serialized["metrics"]["total_inference_time_ms"] == 12.5
    assert serialized["frames"][0]["frame_index"] == 3
    assert serialized["frames"][0]["detections"][0]["track_id"] == 1


def test_video_analysis_writes_annotated_frames_and_versioned_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MockCapture:
        def __init__(self) -> None:
            self.frames = [object(), object()]

        def isOpened(self) -> bool:
            return True

        def get(self, property_id: int) -> float:
            return {1: 25.0, 2: 640.0, 3: 360.0}[property_id]

        def read(self) -> tuple[bool, object | None]:
            return (True, self.frames.pop(0)) if self.frames else (False, None)

        def release(self) -> None:
            pass

    class MockWriter:
        def __init__(self) -> None:
            self.frames: list[object] = []

        def isOpened(self) -> bool:
            return True

        def write(self, frame: object) -> None:
            self.frames.append(frame)

        def release(self) -> None:
            pass

    class MockCv2:
        CAP_PROP_FPS = 1
        CAP_PROP_FRAME_WIDTH = 2
        CAP_PROP_FRAME_HEIGHT = 3
        FONT_HERSHEY_SIMPLEX = 4
        LINE_AA = 5

        def __init__(self) -> None:
            self.writer = MockWriter()

        def VideoCapture(self, path: str) -> MockCapture:
            return MockCapture()

        def VideoWriter(self, *args: object) -> MockWriter:
            return self.writer

        def VideoWriter_fourcc(self, *args: str) -> int:
            return 0

        def rectangle(self, *args: object) -> None:
            pass

        def putText(self, *args: object) -> None:
            pass

    class MockDetector:
        def detect(self, frame: object, frame_index: int, timestamp_ms: float) -> FrameDetections:
            return FrameDetections(
                frame_index,
                timestamp_ms,
                (_detection(ObjectClass.PLAYER, (10, 10, 20, 30)),),
            )

        def provenance(self) -> dict[str, object]:
            return {
                "model_name": "mock",
                "model_version": "v1",
                "weights": "mock.pt",
                "device": "cpu",
                "confidence_threshold": 0.25,
                "class_confidence_thresholds": {},
                "image_size": 640,
                "class_map": {},
            }

    cv2 = MockCv2()
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    results_path = tmp_path / "results.json"

    artifact = analyze_video(
        "input.mp4",
        tmp_path / "annotated.mp4",
        MockDetector(),
        IoUTracker(),
        results_path,
    )

    assert len(cv2.writer.frames) == 2
    assert [frame.frame_index for frame in artifact.frames] == [0, 1]
    assert [frame.timestamp_ms for frame in artifact.frames] == [0.0, 40.0]
    assert json.loads(results_path.read_text(encoding="utf-8"))["schema_version"] == (
        "footballvision.detections.v1"
    )


def test_detector_rejects_invalid_confidence_threshold() -> None:
    with pytest.raises(ValueError, match="confidence_threshold"):
        DetectorConfig(confidence_threshold=1.1)


def test_detector_uses_cuda_when_torch_reports_a_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    )
    model = MockModel()
    detector = YoloDetector(DetectorConfig(device="cuda"), model=model)

    detector.detect(object(), frame_index=0, timestamp_ms=0)

    assert detector.provenance()["device"] == "cuda"
    assert model.kwargs["device"] == "cuda"


def test_detector_supports_configured_referee_class_mapping() -> None:
    detector = YoloDetector(
        DetectorConfig(device="cpu", class_map={0: ObjectClass.REFEREE}),
        model=MockModel(),
    )

    frame = detector.detect(object(), frame_index=0, timestamp_ms=0)

    assert frame.detections[0].object_class == ObjectClass.REFEREE


def _detection(
    object_class: ObjectClass, coordinates: tuple[float, float, float, float]
) -> Detection:
    return Detection(
        object_class=object_class,
        confidence=0.9,
        box=BoundingBox(*coordinates),
        class_id={ObjectClass.PLAYER: 0, ObjectClass.REFEREE: 1, ObjectClass.BALL: 32}[
            object_class
        ],
    )
