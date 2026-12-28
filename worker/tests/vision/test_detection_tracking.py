from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from footballvision_cv import cli
from footballvision_cv.detector import DetectorConfig, YoloDetector
from footballvision_cv.models import (
    BoundingBox,
    Detection,
    DetectionArtifact,
    FrameDetections,
    ObjectClass,
)
from footballvision_cv.tracker import ConfidenceTracker, IoUTracker, TrackerConfig
from footballvision_cv.video import AnalysisCancelledError, analyze_video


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


class MockCapture:
    def __init__(self, frames: list[object]) -> None:
        self.frames = list(frames)
        self.frame_count = len(frames)

    def isOpened(self) -> bool:
        return True

    def get(self, property_id: int) -> float:
        return {1: 25.0, 2: 640.0, 3: 360.0, 4: float(self.frame_count)}[property_id]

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
    CAP_PROP_FRAME_COUNT = 4
    FONT_HERSHEY_SIMPLEX = 5
    LINE_AA = 6

    def __init__(self, frames: list[object]) -> None:
        self.capture = MockCapture(frames)
        self.writer = MockWriter()

    def VideoCapture(self, path: str) -> MockCapture:
        return self.capture

    def VideoWriter(self, *args: object) -> MockWriter:
        return self.writer

    def VideoWriter_fourcc(self, *args: str) -> int:
        return 0

    def rectangle(self, *args: object) -> None:
        pass

    def putText(self, *args: object) -> None:
        pass


class MockVideoDetector:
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


def test_tracker_keeps_ids_through_crowded_player_crossing() -> None:
    tracker = IoUTracker(TrackerConfig(max_center_distance_px=40))
    frames = [
        (10, 40),
        (17, 33),
        (24, 26),
        (33, 17),
        (40, 10),
    ]
    tracked = [
        tracker.update(
            FrameDetections(
                frame_index=index,
                timestamp_ms=index * 40,
                detections=tuple(
                    _detection(ObjectClass.PLAYER, (x - 6, 10, x + 6, 40)) for x in positions
                ),
            )
        )
        for index, positions in enumerate(frames)
    ]

    left_id = tracked[0].detections[0].track_id
    right_id = tracked[0].detections[1].track_id
    assert left_id != right_id
    assert tracked[-1].detections[0].track_id == right_id
    assert tracked[-1].detections[1].track_id == left_id


def test_tracker_expires_track_after_max_age_is_exceeded() -> None:
    tracker = IoUTracker(TrackerConfig(max_age=1))
    first = tracker.update(
        FrameDetections(0, 0, (_detection(ObjectClass.PLAYER, (10, 10, 30, 50)),))
    )
    tracker.update(FrameDetections(1, 40))
    tracker.update(FrameDetections(2, 80))
    reappeared = tracker.update(
        FrameDetections(3, 120, (_detection(ObjectClass.PLAYER, (10, 10, 30, 50)),))
    )

    assert reappeared.detections[0].track_id != first.detections[0].track_id


def test_confidence_tracker_uses_low_scores_to_continue_only() -> None:
    tracker = ConfidenceTracker(high_confidence=0.5, low_confidence=0.25)
    first = tracker.update(
        FrameDetections(0, 0, (_detection(ObjectClass.PLAYER, (10, 10, 30, 50)),))
    )
    low = Detection(ObjectClass.PLAYER, 0.3, BoundingBox(11, 10, 31, 50), 0)
    unmatched_low = Detection(ObjectClass.PLAYER, 0.3, BoundingBox(300, 10, 320, 50), 0)

    second = tracker.update(FrameDetections(1, 40, (low, unmatched_low)))
    third = tracker.update(
        FrameDetections(2, 80, (_detection(ObjectClass.PLAYER, (12, 10, 32, 50)),))
    )

    assert len(second.detections) == 1
    assert second.detections[0].track_id == first.detections[0].track_id
    assert third.detections[0].track_id == first.detections[0].track_id
    assert tracker.provenance()["algorithm"] == "two-pass-confidence-iou"


def test_confidence_tracker_does_not_start_tracks_from_low_scores() -> None:
    tracker = ConfidenceTracker(high_confidence=0.5, low_confidence=0.25)
    low = Detection(ObjectClass.PLAYER, 0.3, BoundingBox(10, 10, 30, 50), 0)

    tracked = tracker.update(FrameDetections(0, 0, (low,)))

    assert tracked.detections == ()
    high = tracker.update(
        FrameDetections(1, 40, (_detection(ObjectClass.PLAYER, (10, 10, 30, 50)),))
    )
    assert high.detections[0].track_id == 1


@pytest.mark.parametrize("low,high", [(-0.1, 0.5), (0.5, 0.5), (0.8, 0.7), (0.1, 1.1)])
def test_confidence_tracker_validates_thresholds(low: float, high: float) -> None:
    with pytest.raises(ValueError):
        ConfidenceTracker(high_confidence=high, low_confidence=low)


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
    cv2 = MockCv2([object(), object()])
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    results_path = tmp_path / "results.json"

    artifact = analyze_video(
        "input.mp4",
        tmp_path / "annotated.mp4",
        MockVideoDetector(),
        IoUTracker(),
        results_path,
    )

    assert len(cv2.writer.frames) == 2
    assert [frame.frame_index for frame in artifact.frames] == [0, 1]
    assert [frame.timestamp_ms for frame in artifact.frames] == [0.0, 40.0]
    assert json.loads(results_path.read_text(encoding="utf-8"))["schema_version"] == (
        "footballvision.detections.v1"
    )


def test_video_analysis_rejects_empty_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv2 = MockCv2([])
    monkeypatch.setitem(sys.modules, "cv2", cv2)

    with pytest.raises(ValueError, match="contains no readable frames"):
        analyze_video(
            "empty.mp4",
            tmp_path / "annotated.mp4",
            MockVideoDetector(),
            IoUTracker(),
        )


def test_video_analysis_rejects_unreadable_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv2 = MockCv2([])
    monkeypatch.setattr(cv2.capture, "isOpened", lambda: False)
    monkeypatch.setitem(sys.modules, "cv2", cv2)

    with pytest.raises(OSError, match="could not open input video"):
        analyze_video(
            "unreadable.mp4",
            tmp_path / "annotated.mp4",
            MockVideoDetector(),
            IoUTracker(),
        )


def test_video_analysis_wraps_detector_failure_with_frame_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BrokenDetector(MockVideoDetector):
        def detect(self, frame: object, frame_index: int, timestamp_ms: float) -> FrameDetections:
            raise ValueError("invalid frame data")

    monkeypatch.setitem(sys.modules, "cv2", MockCv2([object()]))

    with pytest.raises(RuntimeError, match="failed at frame 0") as error:
        analyze_video(
            "broken.mp4",
            tmp_path / "annotated.mp4",
            BrokenDetector(),
            IoUTracker(),
        )

    assert isinstance(error.value.__cause__, ValueError)


def test_video_analysis_streams_jsonl_without_retaining_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cv2 = MockCv2([object(), object(), object()])
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    output = tmp_path / "stream" / "results.jsonl"

    artifact = analyze_video(
        "long.mp4",
        tmp_path / "annotated.mp4",
        MockVideoDetector(),
        IoUTracker(),
        results_jsonl_path=output,
        retain_frames=False,
    )
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert artifact.frames == ()
    assert artifact.as_dict()["metrics"]["frame_count"] == 3
    assert artifact.as_dict()["metrics"]["detection_count"] == 3
    assert [record["type"] for record in records] == [
        "header",
        "frame",
        "frame",
        "frame",
        "summary",
    ]
    assert records[-1]["metrics"]["frame_count"] == 3


def test_video_analysis_preserves_raw_detections_and_reports_frame_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cv2", MockCv2([object(), object(), object()]))
    raw_path = tmp_path / "raw.jsonl"
    tracking_path = tmp_path / "tracking.jsonl"
    progress: list[tuple[int, int]] = []

    analyze_video(
        "match.mp4",
        tmp_path / "annotated.mp4",
        MockVideoDetector(),
        IoUTracker(),
        results_jsonl_path=tracking_path,
        raw_results_jsonl_path=raw_path,
        retain_frames=False,
        progress_callback=lambda processed, total: progress.append((processed, total)),
    )

    raw_frames = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()]
    tracked_frames = [
        json.loads(line)
        for line in tracking_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "frame"
    ]
    assert raw_frames[0]["schema_version"] == "footballvision.raw-detections.jsonl.v1"
    assert raw_frames[1]["detections"][0]["track_id"] is None
    assert tracked_frames[0]["detections"][0]["track_id"] == 1
    assert progress == [(1, 3), (2, 3), (3, 3)]


def test_video_analysis_stops_at_a_cooperative_cancellation_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cv2", MockCv2([object(), object(), object()]))
    progress: list[int] = []

    with pytest.raises(AnalysisCancelledError):
        analyze_video(
            "match.mp4",
            tmp_path / "annotated.mp4",
            MockVideoDetector(),
            IoUTracker(),
            results_jsonl_path=tmp_path / "tracking.jsonl",
            retain_frames=False,
            progress_callback=lambda processed, _total: progress.append(processed),
            cancel_requested=lambda: bool(progress),
        )

    assert progress == [1]


def test_cli_configures_detector_and_streams_results(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, object] = {}

    class FakeDetector:
        def __init__(self, config: DetectorConfig) -> None:
            captured["config"] = config

    def fake_analyze_video(*args: object, **kwargs: object) -> DetectionArtifact:
        captured["video_args"] = args
        captured["video_kwargs"] = kwargs
        config = captured["config"]
        assert isinstance(config, DetectorConfig)
        return DetectionArtifact(
            model_name="mock",
            model_version=config.model_version,
            weights=config.weights,
            device=config.device,
            confidence_threshold=config.confidence_threshold,
            class_confidence_thresholds=config.class_confidence_thresholds,
            image_size=config.image_size,
            class_map={},
            tracker_config=TrackerConfig().__dict__,
            fps=25,
            frame_width=640,
            frame_height=360,
            processed_frame_count=12,
            processed_detection_count=8,
            processed_inference_time_ms=100,
        )

    monkeypatch.setattr(cli, "YoloDetector", FakeDetector)
    monkeypatch.setattr(cli, "analyze_video", fake_analyze_video)

    result = cli.main(
        [
            "match.mp4",
            "--annotated-output",
            "annotated.mp4",
            "--results-jsonl",
            "results.jsonl",
            "--weights",
            "custom.pt",
            "--device",
            "cpu",
            "--image-size",
            "960",
            "--confidence-threshold",
            "0.35",
            "--class-confidence",
            "ball=0.1",
        ]
    )

    config = captured["config"]
    assert isinstance(config, DetectorConfig)
    assert config.weights == "custom.pt"
    assert config.image_size == 960
    assert config.confidence_threshold == 0.35
    assert config.class_confidence_thresholds == {"ball": 0.1}
    assert captured["video_kwargs"] == {
        "results_jsonl_path": Path("results.jsonl"),
        "retain_frames": False,
    }
    assert result == 0
    assert json.loads(capsys.readouterr().out)["frame_count"] == 12


def test_cli_selects_confidence_tracker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured: dict[str, object] = {}

    class FakeDetector:
        def __init__(self, _config: DetectorConfig) -> None:
            pass

    def fake_analyze_video(*args: object, **kwargs: object) -> DetectionArtifact:
        tracker = args[3]
        assert isinstance(tracker, (ConfidenceTracker, IoUTracker))
        captured["tracker"] = tracker
        return DetectionArtifact(
            model_name="mock",
            model_version="v1",
            weights="mock.pt",
            device="cpu",
            confidence_threshold=0.25,
            class_confidence_thresholds={},
            image_size=640,
            class_map={},
            tracker_config=tracker.provenance(),
            fps=25,
            frame_width=640,
            frame_height=360,
            processed_frame_count=1,
            processed_detection_count=0,
            processed_inference_time_ms=1,
        )

    monkeypatch.setattr(cli, "YoloDetector", FakeDetector)
    monkeypatch.setattr(cli, "analyze_video", fake_analyze_video)
    assert (
        cli.main(
            [
                "match.mp4",
                "--annotated-output",
                "annotated.mp4",
                "--results-jsonl",
                "results.jsonl",
                "--tracker",
                "confidence",
                "--tracker-high-confidence",
                "0.6",
                "--tracker-low-confidence",
                "0.2",
            ]
        )
        == 0
    )
    tracker = captured["tracker"]
    assert isinstance(tracker, ConfidenceTracker)
    assert tracker.high_confidence == 0.6
    assert tracker.low_confidence == 0.2
    assert json.loads(capsys.readouterr().out)["frame_count"] == 1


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


def test_tiled_video_updates_tracker_once_per_merged_frame(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from footballvision_cv import Region

    class Frame:
        shape = (360, 640, 3)

        def __getitem__(self, slices):
            return slices[1].start

    class BatchModel:
        names = {0: "person"}

        def predict(self, source, **kwargs):
            assert source == [0, 240]
            return [
                SimpleNamespace(
                    boxes=SimpleNamespace(xyxy=[[300 - x, 10, 340 - x, 90]], conf=[0.9], cls=[0])
                )
                for x in source
            ]

    monkeypatch.setitem(sys.modules, "cv2", MockCv2([Frame(), Frame()]))
    config = DetectorConfig(
        device="cpu", mode="tiled", region=Region(0, 0, 640, 360), tile_width=400, tile_height=360
    )
    tracker = Mock(wraps=IoUTracker())
    artifact = analyze_video(
        tmp_path / "input.mp4", tmp_path / "output.mp4", YoloDetector(config, BatchModel()), tracker
    )
    assert tracker.update.call_count == 2
    assert [len(call.args[0].detections) for call in tracker.update.call_args_list] == [1, 1]
    assert artifact.as_dict()["provenance"]["inference"]["tile_width"] == 400
