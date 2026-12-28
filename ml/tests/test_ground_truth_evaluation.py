from __future__ import annotations

import json

import pytest

from ml.scripts.evaluate_ground_truth import evaluate, load_annotations


def _write_inputs(tmp_path):
    annotations = tmp_path / "labels.json"
    annotations.write_text(
        json.dumps(
            {
                "schema_version": "footballvision.ground-truth.v1",
                "frames": [
                    {
                        "frame_index": 0,
                        "width": 100,
                        "height": 80,
                        "annotations": [
                            {
                                "class": "player",
                                "box": {"x_min": 10, "y_min": 10, "x_max": 30, "y_max": 50},
                                "track_id": 7,
                                "team_id": "team_a",
                            },
                            {
                                "class": "ball",
                                "box": {"x_min": 70, "y_min": 10, "x_max": 75, "y_max": 15},
                                "track_id": None,
                                "team_id": None,
                            },
                        ],
                    },
                    {
                        "frame_index": 30,
                        "width": 100,
                        "height": 80,
                        "annotations": [
                            {
                                "class": "player",
                                "box": {"x_min": 10, "y_min": 10, "x_max": 30, "y_max": 50},
                                "track_id": 7,
                                "team_id": "team_a",
                            }
                        ],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions.jsonl"
    prediction = {
        "type": "frame",
        "frame_index": 0,
        "detections": [
            {
                "object_class": "player",
                "confidence": 0.9,
                "box": {"x_min": 10, "y_min": 10, "x_max": 30, "y_max": 50},
                "track_id": 4,
            },
            {
                "object_class": "ball",
                "confidence": 0.8,
                "box": {"x_min": 0, "y_min": 0, "x_max": 5, "y_max": 5},
                "track_id": 8,
            },
        ],
    }
    changed_id = {
        **prediction,
        "frame_index": 30,
        "detections": [
            {**prediction["detections"][0], "track_id": 12},
            {
                "object_class": "player",
                "confidence": 0.5,
                "box": {"x_min": 50, "y_min": 10, "x_max": 70, "y_max": 50},
                "track_id": 13,
            },
        ],
    }
    predictions.write_text(
        "\n".join(json.dumps(row) for row in (prediction, changed_id)) + "\n",
        encoding="utf-8",
    )
    return annotations, predictions


def test_evaluate_reports_detection_and_track_id_metrics(tmp_path) -> None:
    annotations, predictions = _write_inputs(tmp_path)

    report = evaluate(annotations, predictions)

    assert report["annotated_frames"] == 2
    assert report["classes"]["player"] == {
        "true_positive": 2,
        "false_positive": 1,
        "false_negative": 0,
        "precision": pytest.approx(2 / 3),
        "recall": 1.0,
        "f1": pytest.approx(0.8),
    }
    assert report["classes"]["ball"]["false_positive"] == 1
    assert report["classes"]["ball"]["false_negative"] == 1
    assert report["tracking"]["ground_truth_tracks_observed"] == 1
    assert report["tracking"]["predicted_id_switches"] == 1


def test_loader_rejects_bad_schema_and_out_of_bounds_boxes(tmp_path) -> None:
    annotations, _ = _write_inputs(tmp_path)
    payload = json.loads(annotations.read_text(encoding="utf-8"))
    payload["frames"][0]["annotations"][0]["box"]["x_max"] = 101
    annotations.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="outside frame boundaries"):
        load_annotations(annotations)


def test_evaluate_rejects_invalid_iou_threshold(tmp_path) -> None:
    annotations, predictions = _write_inputs(tmp_path)

    with pytest.raises(ValueError, match="iou_threshold"):
        evaluate(annotations, predictions, 0)
