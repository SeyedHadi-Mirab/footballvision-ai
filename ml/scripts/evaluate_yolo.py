"""Evaluate a trained detector on the prepared dataset's held-out test split."""

from __future__ import annotations

import argparse
import importlib
import json
import numbers
import platform
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml.scripts.prepare_dataset import (
    local_dataset_yaml_text,
    validate_license_metadata,
    verify_prepared_dataset,
)
from ml.scripts.provenance import dependency_versions
from ml.scripts.provenance import sha256_file as _sha256_file


def _load_model(weights: Path) -> Any:
    try:
        ultralytics = importlib.import_module("ultralytics")
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required for evaluation. Install a reviewed Ultralytics "
            "version and confirm its AGPL-3.0 licensing is compatible with your use."
        ) from error
    return ultralytics.YOLO(str(weights))


def _number(value: object) -> float | None:
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    return None


def evaluate(args: argparse.Namespace) -> Path:
    if args.imgsz <= 0 or args.imgsz % 32:
        raise ValueError("--imgsz must be a positive multiple of 32.")
    if args.batch < 1:
        raise ValueError("--batch must be a positive integer.")
    dataset_root = args.dataset.expanduser().resolve(strict=True)
    weights = args.weights.expanduser().resolve(strict=True)
    if not weights.is_file():
        raise ValueError(f"Checkpoint path is not a file: {weights}")
    validate_license_metadata(args.pretrained_license, args.pretrained_license_url)
    dataset_yaml = dataset_root / "dataset.yaml"
    dataset_manifest_path = dataset_root / "dataset-manifest.json"
    split_manifest_path = dataset_root / "splits.json"
    for path in (dataset_yaml, dataset_manifest_path, split_manifest_path):
        if not path.is_file():
            raise ValueError(f"Prepared dataset is incomplete; missing {path.name}.")

    dataset_manifest, split_manifest = verify_prepared_dataset(dataset_root)
    test_images = split_manifest.get("images", {}).get("test", [])
    if not test_images:
        raise ValueError("Cannot evaluate: the prepared test split is empty.")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")

    model = _load_model(weights)
    versions = dependency_versions()
    with tempfile.TemporaryDirectory(prefix="footballvision-eval-") as temp_dir:
        local_yaml = Path(temp_dir) / "dataset.local.yaml"
        local_yaml.write_text(local_dataset_yaml_text(dataset_root), encoding="utf-8")
        local_yaml_hash = _sha256_file(local_yaml)
        result = model.val(
            data=str(local_yaml),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            plots=False,
            save_json=False,
        )
    box = getattr(result, "box", None)
    if box is None:
        raise RuntimeError("Ultralytics evaluation returned no detection metrics.")
    class_map = dataset_manifest["category_map"]
    class_names = {value["class_id"]: value["name"] for value in class_map.values()}
    class_ap = getattr(box, "maps", [])
    speed = getattr(result, "speed", {})
    report = {
        "schema_version": 1,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "split": "test",
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_version": dataset_manifest["dataset_version"],
        "dataset_manifest_sha256": _sha256_file(dataset_manifest_path),
        "split_manifest_sha256": _sha256_file(split_manifest_path),
        "dataset_config_sha256": local_yaml_hash,
        "test_image_count": len(test_images),
        "weights_sha256": _sha256_file(weights),
        "weights_file": weights.name,
        "dataset_license": dataset_manifest["source"]["license"],
        "dataset_license_url": dataset_manifest["source"]["license_url"],
        "dataset_source_url": dataset_manifest["source"]["url"],
        "pretrained_weights_license": args.pretrained_license,
        "pretrained_weights_license_url": args.pretrained_license_url,
        "ultralytics_license": "AGPL-3.0",
        "dependency_versions": versions,
        "ultralytics_version": versions["ultralytics"],
        "torch_version": versions["torch"],
        "uv_lock_sha256": _sha256_file(Path(__file__).resolve().parents[2] / "uv.lock"),
        "python_version": platform.python_version(),
        "evaluation_config": {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": args.device,
        },
        "metrics": {
            "map50": _number(getattr(box, "map50", None)),
            "map50_95": _number(getattr(box, "map", None)),
            "precision": _number(getattr(box, "mp", None)),
            "recall": _number(getattr(box, "mr", None)),
            "per_class_ap50_95": {
                class_names[index]: _number(value)
                for index, value in enumerate(class_ap)
                if index in class_names
            },
            "speed_ms_per_image": {
                str(key): _number(value)
                for key, value in speed.items()
                if _number(value) is not None
            },
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Prepared dataset version directory."
    )
    parser.add_argument(
        "--weights", type=Path, required=True, help="Trained checkpoint to evaluate."
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0", help="CUDA index, such as 0, or cpu.")
    parser.add_argument("--pretrained-license", required=True)
    parser.add_argument("--pretrained-license-url", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = evaluate(args)
    print(f"Test evaluation written: {report}")


if __name__ == "__main__":
    main()
