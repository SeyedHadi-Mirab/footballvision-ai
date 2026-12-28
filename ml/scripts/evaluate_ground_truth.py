"""Compare video detection JSONL with manually labeled frame boxes."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

CLASSES = {"player", "referee", "ball"}


def load_annotations(path: str | Path) -> dict[int, dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != "footballvision.ground-truth.v1":
        raise ValueError("unsupported ground-truth schema_version")
    frames = payload.get("frames")
    if not isinstance(frames, list):
        raise ValueError("ground-truth frames must be a list")
    result: dict[int, dict[str, Any]] = {}
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("each ground-truth frame must be an object")
        index = frame.get("frame_index")
        width, height = frame.get("width"), frame.get("height")
        annotations = frame.get("annotations")
        if type(index) is not int or index < 0 or index in result:
            raise ValueError("frame_index must be a unique non-negative integer")
        if type(width) is not int or type(height) is not int or width < 1 or height < 1:
            raise ValueError(f"frame {index} must have positive integer dimensions")
        if not isinstance(annotations, list):
            raise ValueError(f"frame {index} annotations must be a list")
        for item in annotations:
            _validate_box(item, width, height, "annotation")
        result[index] = frame
    return result


def load_predictions(path: str | Path) -> dict[int, list[dict[str, Any]]]:
    frames: dict[int, list[dict[str, Any]]] = {}
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at line {line_number}") from error
            if record.get("type") != "frame":
                continue
            index = record.get("frame_index")
            detections = record.get("detections")
            if type(index) is not int or index < 0 or index in frames:
                raise ValueError(f"line {line_number} has invalid or duplicate frame_index")
            if not isinstance(detections, list):
                raise ValueError(f"line {line_number} detections must be a list")
            for detection in detections:
                if not isinstance(detection, dict):
                    raise ValueError(f"line {line_number} has an invalid detection")
                confidence = detection.get("confidence")
                if (
                    not isinstance(confidence, (int, float))
                    or not math.isfinite(confidence)
                    or not 0 <= confidence <= 1
                ):
                    raise ValueError(f"line {line_number} has invalid confidence")
                box = detection.get("box")
                if not isinstance(box, dict):
                    raise ValueError(f"line {line_number} detection needs a box")
                _validate_box(
                    {
                        "class": detection.get("object_class"),
                        "box": box,
                        "track_id": detection.get("track_id"),
                    },
                    math.inf,
                    math.inf,
                    "prediction",
                )
            frames[index] = detections
    return frames


def evaluate(
    annotations_path: str | Path,
    predictions_path: str | Path,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    labels = load_annotations(annotations_path)
    predictions = load_predictions(predictions_path)
    by_class: dict[str, dict[str, int | float]] = {
        name: {"true_positive": 0, "false_positive": 0, "false_negative": 0}
        for name in sorted(CLASSES)
    }
    matched_ids: dict[int, list[tuple[int, int | None]]] = defaultdict(list)

    for frame_index, frame in labels.items():
        ground_truth = frame["annotations"]
        frame_predictions = predictions.get(frame_index, [])
        for class_name in sorted(CLASSES):
            truth = [item for item in ground_truth if item["class"] == class_name]
            candidates = [item for item in frame_predictions if item["object_class"] == class_name]
            candidates.sort(key=lambda item: item.get("confidence", 0), reverse=True)
            used: set[int] = set()
            true_positive = 0
            for prediction in candidates:
                options = [
                    (_iou(prediction["box"], target["box"]), target_index)
                    for target_index, target in enumerate(truth)
                    if target_index not in used
                ]
                overlap, target_index = max(options, default=(0.0, -1))
                if overlap < iou_threshold:
                    continue
                used.add(target_index)
                true_positive += 1
                target = truth[target_index]
                if class_name == "player" and target.get("track_id") is not None:
                    pred_id = prediction.get("track_id")
                    matched_ids[target["track_id"]].append((frame_index, pred_id))
            by_class[class_name]["true_positive"] += true_positive
            by_class[class_name]["false_positive"] += len(candidates) - true_positive
            by_class[class_name]["false_negative"] += len(truth) - true_positive

    metrics: dict[str, Any] = {}
    for class_name, counts in by_class.items():
        tp, fp, fn = counts["true_positive"], counts["false_positive"], counts["false_negative"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        counts.update(
            precision=precision,
            recall=recall,
            f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        )
        metrics[class_name] = counts

    switches = 0
    identified_observations = 0
    for observations in matched_ids.values():
        previous: int | None = None
        for _, prediction_id in sorted(observations):
            if prediction_id is None:
                continue
            identified_observations += 1
            if previous is not None and prediction_id != previous:
                switches += 1
            previous = prediction_id

    return {
        "schema_version": "footballvision.evaluation.v1",
        "iou_threshold": iou_threshold,
        "annotated_frames": len(labels),
        "classes": metrics,
        "tracking": {
            "ground_truth_tracks_observed": len(matched_ids),
            "matched_observations_with_predicted_id": identified_observations,
            "predicted_id_switches": switches,
        },
        "interpretation": "Metrics apply only to manually annotated frames and labels.",
    }


def _validate_box(item: Any, width: float, height: float, kind: str) -> None:
    if not isinstance(item, dict) or item.get("class") not in CLASSES:
        raise ValueError(f"{kind} class must be player, referee, or ball")
    box = item.get("box")
    if not isinstance(box, dict):
        raise ValueError(f"{kind} needs a box")
    try:
        left, top, right, bottom = (float(box[key]) for key in ("x_min", "y_min", "x_max", "y_max"))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{kind} has invalid box coordinates") from error
    if not all(math.isfinite(value) for value in (left, top, right, bottom)):
        raise ValueError(f"{kind} coordinates must be finite")
    if left < 0 or top < 0 or right <= left or bottom <= top or right > width or bottom > height:
        raise ValueError(f"{kind} box is outside frame boundaries")
    track_id = item.get("track_id")
    if track_id is not None and (type(track_id) is not int or track_id < 0):
        raise ValueError(f"{kind} track_id must be a non-negative integer or null")


def _iou(left: dict[str, float], right: dict[str, float]) -> float:
    width = max(0.0, min(left["x_max"], right["x_max"]) - max(left["x_min"], right["x_min"]))
    height = max(0.0, min(left["y_max"], right["y_max"]) - max(left["y_min"], right["y_min"]))
    intersection = width * height
    left_area = (left["x_max"] - left["x_min"]) * (left["y_max"] - left["y_min"])
    right_area = (right["x_max"] - right["x_min"]) * (right["y_max"] - right["y_min"])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("predictions_jsonl", type=Path)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.annotations, args.predictions_jsonl, args.iou_threshold)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
