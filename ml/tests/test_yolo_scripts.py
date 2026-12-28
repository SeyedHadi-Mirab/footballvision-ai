import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from test_dataset_pipeline import _coco_fixture

from ml.scripts import evaluate_yolo, train_yolo
from ml.scripts.prepare_dataset import prepare_dataset


def _prepared_dataset(tmp_path: Path) -> Path:
    source, annotations, _ = _coco_fixture(tmp_path)
    return prepare_dataset(source, annotations, tmp_path / "prepared")


def test_cpu_training_records_config_and_checkpoint_without_ultralytics(
    tmp_path: Path, monkeypatch
) -> None:
    dataset = _prepared_dataset(tmp_path)
    output = tmp_path / "runs" / "cpu-smoke"
    train_calls = {}

    class FakeModel:
        trainer = None

        def train(self, **kwargs):
            train_calls.update(kwargs)
            best = Path(kwargs["project"]) / kwargs["name"] / "weights" / "best.pt"
            best.parent.mkdir(parents=True)
            best.write_bytes(b"synthetic-checkpoint")
            self.trainer = SimpleNamespace(best=best, metrics={"train/box_loss": 0.25})

    monkeypatch.setattr(train_yolo, "_load_model", lambda _: FakeModel())
    monkeypatch.setattr(train_yolo.importlib.metadata, "version", lambda _: "test-version")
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
    assert Path(manifest_path.parent / manifest["best_checkpoint"]).is_file()
    assert train_calls["device"] == "cpu"
    assert train_calls["data"] == str(dataset / "dataset.yaml")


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
                maps=[0.5],
            )
            return SimpleNamespace(box=box, speed={"inference": 3.5})

    monkeypatch.setattr(evaluate_yolo, "_load_model", lambda _: FakeModel())
    monkeypatch.setattr(evaluate_yolo.importlib.metadata, "version", lambda _: "test-version")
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
    assert report["metrics"]["per_class_ap50_95"] == {"ball": 0.5}
    assert report["dataset_version"] == "v1"
