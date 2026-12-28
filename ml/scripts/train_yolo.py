"""Fine-tune a supported Ultralytics YOLO detector and record run provenance."""

from __future__ import annotations

import argparse
import importlib
import json
import numbers
import platform
import subprocess
import uuid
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

SUPPORTED_MODELS = ("yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt")


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _numeric_metrics(source: object) -> dict[str, float]:
    if not isinstance(source, dict):
        return {}
    return {
        str(key): float(value)
        for key, value in source.items()
        if isinstance(value, numbers.Real) and not isinstance(value, bool)
    }


def _load_model(model_name: str) -> Any:
    try:
        ultralytics = importlib.import_module("ultralytics")
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required for training. Install a reviewed Ultralytics "
            "version and confirm its AGPL-3.0 licensing is compatible with your use."
        ) from error
    return ultralytics.YOLO(model_name)


def _initial_checkpoint_path(model: Any, model_selection: str) -> Path:
    for candidate in (getattr(model, "ckpt_path", None), model_selection):
        if not isinstance(candidate, (str, Path)) or not candidate:
            continue
        try:
            path = Path(candidate).expanduser().resolve(strict=True)
        except FileNotFoundError:
            continue
        if path.is_file():
            return path
    raise RuntimeError(
        "Could not resolve the actual initial pretrained checkpoint path; "
        "the training run was not started."
    )


def run_training(args: argparse.Namespace) -> Path:
    if args.imgsz <= 0 or args.imgsz % 32:
        raise ValueError("--imgsz must be a positive multiple of 32.")
    if args.batch < 1:
        raise ValueError("--batch must be a positive integer.")
    if args.epochs < 1 or args.patience < 0 or args.workers < 0:
        raise ValueError("--epochs must be positive; --patience and --workers cannot be negative.")
    if args.lr <= 0:
        raise ValueError("--lr must be positive.")
    if not args.license_reviewed:
        raise ValueError("Review dataset, pretrained-weight, and Ultralytics licenses first.")
    validate_license_metadata(args.pretrained_license, args.pretrained_license_url)

    dataset_root = args.dataset.expanduser().resolve(strict=True)
    dataset_yaml = dataset_root / "dataset.yaml"
    dataset_manifest_path = dataset_root / "dataset-manifest.json"
    split_manifest_path = dataset_root / "splits.json"
    for path in (dataset_yaml, dataset_manifest_path, split_manifest_path):
        if not path.is_file():
            raise ValueError(f"Prepared dataset is incomplete; missing {path.name}.")
    dataset_manifest, split_manifest = verify_prepared_dataset(dataset_root)
    if not split_manifest.get("images", {}).get("train") or not split_manifest.get(
        "images", {}
    ).get("val"):
        raise ValueError("Training requires non-empty train and validation splits.")
    if not split_manifest.get("images", {}).get("test"):
        raise ValueError("Prepared dataset has no test split.")

    run_directory = args.output.expanduser().resolve()
    if run_directory.exists():
        raise FileExistsError(f"Training run output already exists: {run_directory}")
    run_directory.mkdir(parents=True)
    local_yaml = run_directory / "dataset.local.yaml"
    local_yaml.write_text(local_dataset_yaml_text(dataset_root), encoding="utf-8")

    started_at = datetime.now(UTC)
    repo_root = Path(__file__).resolve().parents[2]
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_directory.name,
        "status": "running",
        "started_at": started_at.isoformat(),
        "code_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_version": dataset_manifest["dataset_version"],
        "dataset_license": dataset_manifest["source"]["license"],
        "dataset_license_url": dataset_manifest["source"]["license_url"],
        "dataset_source_url": dataset_manifest["source"]["url"],
        "dataset_manifest_sha256": _sha256_file(dataset_manifest_path),
        "split_manifest_sha256": _sha256_file(split_manifest_path),
        "dataset_config_sha256": _sha256_file(local_yaml),
        "train_image_count": len(split_manifest["images"]["train"]),
        "validation_image_count": len(split_manifest["images"]["val"]),
        "test_image_count": len(split_manifest["images"]["test"]),
        "model": args.model,
        "pretrained_weights_license": args.pretrained_license,
        "pretrained_weights_license_url": args.pretrained_license_url,
        "license_reviewed": True,
        "ultralytics_license": "AGPL-3.0",
        "hyperparameters": {
            "imgsz": args.imgsz,
            "batch": args.batch,
            "epochs": args.epochs,
            "patience": args.patience,
            "lr0": args.lr,
            "workers": args.workers,
            "seed": args.seed,
            "device": args.device,
            "amp": args.amp,
            "cache": False,
            "optimizer": "AdamW",
        },
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "uv_lock_sha256": _sha256_file(repo_root / "uv.lock"),
    }
    manifest_path = run_directory / "run-manifest.json"
    _write_manifest(manifest_path, manifest)
    try:
        model = _load_model(args.model)
        initial_weights = _initial_checkpoint_path(model, args.model)
        versions = dependency_versions()
        manifest.update(
            {
                "dependency_versions": versions,
                "ultralytics_version": versions["ultralytics"],
                "torch_version": versions["torch"],
                "initial_pretrained_checkpoint": initial_weights.name,
                "initial_pretrained_weights_sha256": _sha256_file(initial_weights),
            }
        )
        _write_manifest(manifest_path, manifest)

        torch = None
        if args.device != "cpu":
            try:
                torch = importlib.import_module("torch")
            except ImportError as error:
                raise RuntimeError("PyTorch is required for CUDA training.") from error
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        model.train(
            data=str(local_yaml),
            imgsz=args.imgsz,
            batch=args.batch,
            epochs=args.epochs,
            lr0=args.lr,
            patience=args.patience,
            workers=args.workers,
            seed=args.seed,
            device=args.device,
            amp=args.amp,
            cache=False,
            optimizer="AdamW",
            pretrained=True,
            project=str(run_directory.parent),
            name=run_directory.name,
            exist_ok=True,
        )
        trainer = getattr(model, "trainer", None)
        best_path = Path(getattr(trainer, "best", run_directory / "weights" / "best.pt"))
        if not best_path.is_file():
            raise RuntimeError(f"Training completed but best checkpoint is missing: {best_path}")
        metrics = _numeric_metrics(getattr(trainer, "metrics", {}))
        manifest.update(
            {
                "status": "completed",
                "completed_at": datetime.now(UTC).isoformat(),
                "metrics": metrics,
                "best_checkpoint": str(best_path.relative_to(run_directory)),
                "best_checkpoint_sha256": _sha256_file(best_path),
            }
        )
        if args.device != "cpu" and torch is not None and torch.cuda.is_available():
            manifest["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except Exception as error:
        manifest.update(
            {
                "status": "failed",
                "completed_at": datetime.now(UTC).isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        _write_manifest(manifest_path, manifest)
        raise

    _write_manifest(manifest_path, manifest)
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Prepared dataset version directory."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="New run directory (defaults to .data/ml-runs/<timestamp>-<id>).",
    )
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="0", help="CUDA index, such as 0, or cpu.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", default=True)
    parser.add_argument(
        "--pretrained-license", help="License identifier for selected pretrained weights."
    )
    parser.add_argument(
        "--pretrained-license-url", help="Terms URL for selected pretrained weights."
    )
    parser.add_argument(
        "--license-reviewed",
        action="store_true",
        help="Confirm that dataset, weight, and framework terms were reviewed.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.output is None:
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        args.output = Path(".data/ml-runs") / run_id
    manifest = run_training(args)
    print(f"Training run recorded: {manifest}")


if __name__ == "__main__":
    main()
