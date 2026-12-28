"""YOLO-backed detector stage with configurable classes and confidence."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from footballvision_cv.models import BoundingBox, Detection, FrameDetections, ObjectClass


class YoloModel(Protocol):
    names: Any

    def predict(self, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class DetectorConfig:
    weights: str = "yolo11n.pt"
    confidence_threshold: float = 0.25
    class_confidence_thresholds: dict[str, float] = field(default_factory=dict)
    image_size: int = 1280
    device: str = "auto"
    class_map: dict[int, ObjectClass] = field(default_factory=dict)
    model_name: str = "ultralytics-yolo"
    model_version: str = "unspecified"

    def __post_init__(self) -> None:
        if not self.weights.strip():
            raise ValueError("weights must not be empty")
        _validate_threshold(self.confidence_threshold, "confidence_threshold")
        for class_name, threshold in self.class_confidence_thresholds.items():
            if class_name not in {item.value for item in ObjectClass}:
                raise ValueError(f"unsupported object class threshold: {class_name}")
            _validate_threshold(threshold, f"{class_name} confidence threshold")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32")
        cuda_device = self.device.removeprefix("cuda:")
        if self.device not in {"auto", "cpu", "cuda"} and (
            not self.device.startswith("cuda:") or not cuda_device.isdecimal()
        ):
            raise ValueError(
                "device must be 'auto', 'cpu', 'cuda', or a CUDA device such as 'cuda:0'"
            )
        if any(class_id < 0 for class_id in self.class_map):
            raise ValueError("class_map IDs must be non-negative")
        if any(
            not isinstance(object_class, ObjectClass) for object_class in self.class_map.values()
        ):
            raise ValueError("class_map values must be ObjectClass values")


class YoloDetector:
    """Run pretrained Ultralytics YOLO inference for players, referees and balls."""

    def __init__(
        self, config: DetectorConfig | None = None, model: YoloModel | None = None
    ) -> None:
        self.config = config or DetectorConfig()
        self.device = _resolve_device(self.config.device)
        if model is None:
            try:
                from ultralytics import YOLO  # type: ignore[import-not-found]
            except ImportError as error:
                raise RuntimeError(
                    "YOLO inference requires the optional 'ultralytics' package"
                ) from error
            model = YOLO(self.config.weights)
        self._model = model

    def detect(self, frame: object, frame_index: int, timestamp_ms: float) -> FrameDetections:
        start = time.perf_counter()
        prediction_threshold = min(
            (self.config.confidence_threshold, *self.config.class_confidence_thresholds.values())
        )
        results = self._model.predict(
            source=frame,
            conf=prediction_threshold,
            device=self.device,
            imgsz=self.config.image_size,
            verbose=False,
        )
        detections = tuple(
            detection
            for result in results
            for detection in self._parse_result(result)
            if detection.confidence
            >= self.config.class_confidence_thresholds.get(
                detection.object_class.value, self.config.confidence_threshold
            )
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        return FrameDetections(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            detections=detections,
            inference_time_ms=elapsed_ms,
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "model_name": self.config.model_name,
            "model_version": self.config.model_version,
            "weights": self.config.weights,
            "device": self.device,
            "confidence_threshold": self.config.confidence_threshold,
            "class_confidence_thresholds": dict(self.config.class_confidence_thresholds),
            "image_size": self.config.image_size,
            "class_map": {
                str(class_id): object_class.value
                for class_id, object_class in self.config.class_map.items()
            },
        }

    def _parse_result(self, result: object) -> list[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        coordinates = _to_list(getattr(boxes, "xyxy", ()))
        confidences = _to_list(getattr(boxes, "conf", ()))
        class_ids = _to_list(getattr(boxes, "cls", ()))
        if not len(coordinates) == len(confidences) == len(class_ids):
            raise ValueError(
                "YOLO box coordinates, confidences and class IDs must have equal lengths"
            )
        names = getattr(result, "names", getattr(self._model, "names", {}))
        detections: list[Detection] = []
        for row, confidence, raw_class_id in zip(coordinates, confidences, class_ids, strict=False):
            class_id = int(_scalar(raw_class_id))
            object_class = self._object_class(class_id, names)
            if object_class is None:
                continue
            coordinate_values = _to_list(row)
            if len(coordinate_values) != 4:
                continue
            try:
                box = BoundingBox(*(_scalar(value) for value in coordinate_values))
                detections.append(
                    Detection(
                        object_class=object_class,
                        confidence=_scalar(confidence),
                        box=box,
                        class_id=class_id,
                    )
                )
            except ValueError:
                continue
        return detections

    def _object_class(self, class_id: int, names: Any) -> ObjectClass | None:
        if class_id in self.config.class_map:
            return self.config.class_map[class_id]
        name = _class_name(names, class_id)
        if name in {"person", "player", "football player"}:
            return ObjectClass.PLAYER
        if name in {"referee", "official", "linesman", "assistant referee"}:
            return ObjectClass.REFEREE
        if name in {"ball", "sports ball", "football"}:
            return ObjectClass.BALL
        return None


def _validate_threshold(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and between 0 and 1")


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return requested
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        if requested == "auto":
            return "cpu"
        raise RuntimeError("CUDA inference requires PyTorch with CUDA support") from None

    if torch.cuda.is_available():
        return "cuda" if requested == "auto" else requested
    if requested == "auto":
        return "cpu"
    raise RuntimeError("CUDA was requested but no CUDA-enabled device is available")


def _to_list(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _scalar(value: Any) -> float:
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        value = names.get(class_id, names.get(str(class_id), ""))
    elif isinstance(names, (list, tuple)) and class_id < len(names):
        value = names[class_id]
    else:
        value = ""
    return str(value).strip().lower()
