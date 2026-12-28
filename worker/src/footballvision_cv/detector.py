"""YOLO-backed detector stage with configurable classes and confidence."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from importlib import import_module
from itertools import islice
from typing import Any, Protocol

from footballvision_cv.models import BoundingBox, Detection, FrameDetections, ObjectClass
from footballvision_cv.regions import Region, merge_tiles, validate_grid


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

    mode: str = "full"
    region: Region | None = None
    tile_width: int = 768
    tile_height: int = 384
    overlap: float = 0.25
    nms_iou: float = 0.5

    def __post_init__(self) -> None:
        if self.mode not in {"full", "crop", "tiled"}:
            raise ValueError("mode must be full, crop or tiled")
        if (self.region is None) != (self.mode == "full"):
            raise ValueError("crop and tiled require a region, full does not accept one")
        if self.mode == "tiled":
            validate_grid(self.tile_width, self.tile_height, self.overlap)
            _validate_threshold(self.nms_iou, "nms_iou")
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
                YOLO = import_module("ultralytics").YOLO
            except ImportError as error:
                raise RuntimeError(
                    "YOLO inference requires the optional 'ultralytics' package"
                ) from error
            model = YOLO(self.config.weights)
        self._model = model

    def detect(self, frame: object, frame_index: int, timestamp_ms: float) -> FrameDetections:
        start = time.perf_counter()
        region = self.config.region
        if region is None:
            detections = tuple(d for group in self._predict(frame) for d in group)
        else:
            detections = self._regional(frame, region)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return FrameDetections(
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            detections=detections,
            inference_time_ms=elapsed_ms,
        )

    def _predict(self, source: object) -> list[tuple[Detection, ...]]:
        prediction_threshold = min(
            (self.config.confidence_threshold, *self.config.class_confidence_thresholds.values())
        )
        results = self._model.predict(
            source=source,
            conf=prediction_threshold,
            device=self.device,
            imgsz=self.config.image_size,
            verbose=False,
        )
        return [
            tuple(
                detection
                for detection in self._parse_result(result)
                if detection.confidence
                >= self.config.class_confidence_thresholds.get(
                    detection.object_class.value, self.config.confidence_threshold
                )
            )
            for result in results
        ]

    def _regional(self, frame: Any, region: Region) -> tuple[Detection, ...]:
        cfg = self.config
        if region.right > frame.shape[1] or region.bottom > frame.shape[0]:
            raise ValueError(f"region {region} exceeds frame dimensions {frame.shape[:2]}")
        tiles = (
            region.tiles(cfg.tile_width, cfg.tile_height, cfg.overlap)
            if cfg.mode == "tiled"
            else iter([region])
        )
        candidates = []
        # Bound GPU batch size even for large grids.
        while batch := list(islice(tiles, 6)):
            views = [frame[t.top : t.bottom, t.left : t.right] for t in batch]
            groups = self._predict(views if len(batch) > 1 else views[0])
            for tile, group in zip(batch, groups, strict=True):
                for detection in group:
                    mapped = tile.project(detection)
                    if mapped is not None:
                        candidates.append((tile, mapped))
        if cfg.mode == "crop":
            return tuple(d for _, d in candidates)
        return merge_tiles(candidates, cfg.nms_iou)

    def provenance(self) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self.config.region:
            cfg = self.config
            info: dict[str, Any] = dict(mode=cfg.mode, region=asdict(self.config.region))
            if cfg.mode == "tiled":
                info.update(
                    tile_width=cfg.tile_width,
                    tile_height=cfg.tile_height,
                    overlap=cfg.overlap,
                    nms_iou=cfg.nms_iou,
                )
            extra["inference"] = info
        return {
            **extra,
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
        torch = import_module("torch")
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
