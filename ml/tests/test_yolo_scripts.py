import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_dataset_pipeline import _coco_fixture

from ml.scripts import evaluate_yolo, train_yolo
from ml.scripts.prepare_dataset import DatasetValidationError, prepare_dataset


def _prepared_dataset(tmp_path: Path) -> Path:
    source, annotations, _ = _coco_fixture(tmp_path)
    return prepare_dataset(source, annotations, tmp_path / "prepared")


def test_cpu_training_records_config_and_checkpoint_without_ultralytics(
    tmp_path: Path, monkeypatch
) -> None:
    dataset = _prepared_dataset(tmp_path)
    output = tmp_path / "runs" / "cpu-smoke"
    initial_weights = tmp_path / "initial.pt"
    initial_weights.write_bytes(b"synthetic-initial-weights")
    train_calls = {}

    class FakeModel:
        ckpt_path = initial_weights
        trainer = None

        def train(self, **kwargs):
            train_calls.update(kwargs)
            best = Path(kwargs["project"]) / kwargs["name"] / "weights" / "best.pt"
            best.parent.mkdir(parents=True)
            best.write_bytes(b"synthetic-checkpoint")
            self.trainer = SimpleNamespace(best=best, metrics={"train/box_loss": 0.25})

    monkeypatch.setattr(train_yolo, "_load_model", lambda _: FakeModel())
    monkeypatch.setattr(
        train_yolo,
        "dependency_versions",
        lambda: {"Pillow": "13.0.0", "torch": "test-torch", "ultralytics": "test-ul"},
    )
    args = argparse.Namespace(
        dataset=dataset,
        output=output,
        imgsz=640,
        batch=1,
        epochs=1,
        patience=0,
        workers=0,
        lr=0.001,
        license_reviewed=True,
        pretrained_license="CC-BY-4.0",
        pretrained_license_url="https://example.test/weights-license",
        model="yolo11n.pt",
        seed=3,
        device="cpu",
        amp=False,
    )

    manifest_path = train_yolo.run_training(args)

    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "completed"
    assert manifest["hyperparameters"]["device"] == "cpu"
    assert manifest["hyperparameters"]["batch"] == 1
    assert manifest["dataset_license"] == "CC-BY-4.0"
    assert manifest["metrics"] == {"train/box_loss": 0.25}
    assert (
        manifest["initial_pretrained_weights_sha256"]
        == hashlib.sha256(initial_weights.read_bytes()).hexdigest()
    )
    assert manifest["dependency_versions"]["Pillow"] == "13.0.0"
    assert manifest["uv_lock_sha256"]
    assert Path(manifest_path.parent / manifest["best_checkpoint"]).is_file()
    assert train_calls["device"] == "cpu"
    local_yaml = Path(train_calls["data"])
    assert local_yaml == output / "dataset.local.yaml"
    assert f"path: {json.dumps(str(dataset.resolve()))}" in local_yaml.read_text()


def test_evaluation_always_uses_held_out_test_split(tmp_path: Path, monkeypatch) -> None:
    dataset = _prepared_dataset(tmp_path)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"synthetic-checkpoint")
    output = tmp_path / "report.json"
    validation_calls = {}

    class FakeModel:
        def val(self, **kwargs):
            validation_calls.update(kwargs)
            box = SimpleNamespace(
                map50=0.75,
                map=0.5,
                mp=0.8,
                mr=0.7,
                maps=[0.1, 0.2, 0.3, 0.5],
            )
            validation_calls["local_config"] = Path(kwargs["data"]).read_text()
            return SimpleNamespace(box=box, speed={"inference": 3.5})

    monkeypatch.setattr(evaluate_yolo, "_load_model", lambda _: FakeModel())
    monkeypatch.setattr(
        evaluate_yolo,
        "dependency_versions",
        lambda: {"Pillow": "13.0.0", "torch": "test-torch", "ultralytics": "test-ul"},
    )
    args = argparse.Namespace(
        dataset=dataset,
        weights=weights,
        output=output,
        imgsz=640,
        batch=1,
        device="cpu",
        pretrained_license="CC-BY-4.0",
        pretrained_license_url="https://example.test/weights-license",
    )

    report_path = evaluate_yolo.evaluate(args)

    report = json.loads(report_path.read_text())
    assert validation_calls["split"] == "test"
    assert report["split"] == "test"
    assert report["metrics"]["map50"] == 0.75
    assert report["metrics"]["per_class_ap50_95"]["ball"] == 0.5
    assert report["dataset_version"] == "v1"
    assert f"path: {json.dumps(str(dataset.resolve()))}" in validation_calls["local_config"]


def test_training_and_evaluation_reject_unexpected_files_before_model_load(
    tmp_path: Path, monkeypatch
) -> None:
    dataset = _prepared_dataset(tmp_path)
    extra_label = dataset / "labels" / "train" / "unexpected.txt"
    extra_label.write_text("0 0.5 0.5 1 1\n")

    def unexpected_model_load(_):
        raise AssertionError("model loaded before dataset validation")

    monkeypatch.setattr(train_yolo, "_load_model", unexpected_model_load)
    monkeypatch.setattr(evaluate_yolo, "_load_model", unexpected_model_load)
    common = {
        "dataset": dataset,
        "imgsz": 640,
        "batch": 1,
        "device": "cpu",
        "pretrained_license": "CC-BY-4.0",
        "pretrained_license_url": "https://example.test/weights-license",
    }
    training_args = argparse.Namespace(
        **common,
        output=tmp_path / "run",
        epochs=1,
        patience=0,
        workers=0,
        lr=0.001,
        license_reviewed=True,
        model="yolo11n.pt",
        seed=0,
        amp=False,
    )
    evaluation_weights = tmp_path / "weights.pt"
    evaluation_weights.write_bytes(b"synthetic-checkpoint")
    evaluation_args = argparse.Namespace(
        **common,
        weights=evaluation_weights,
        output=tmp_path / "report.json",
    )

    with pytest.raises(DatasetValidationError, match="prepared labels"):
        train_yolo.run_training(training_args)
    with pytest.raises(DatasetValidationError, match="prepared labels"):
        evaluate_yolo.evaluate(evaluation_args)
