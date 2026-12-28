"""Validate COCO annotations and create a grouped YOLO dataset."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import subprocess
import tempfile
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from PIL import Image

from ml.scripts.provenance import sha256_file as _sha256_file

DETECTOR_CLASSES = ("player", "goalkeeper", "referee", "ball")
DETECTOR_CLASS_IDS = {name: index for index, name in enumerate(DETECTOR_CLASSES)}


class DatasetValidationError(ValueError):
    """Raised when source data cannot be safely used for training."""


@dataclass(frozen=True)
class ValidatedDataset:
    info: dict[str, Any]
    images: list[dict[str, Any]]
    annotations: list[dict[str, Any]]
    categories: list[dict[str, Any]]
    image_paths: dict[int, Path]
    image_sha256: dict[int, str]
    group_key: str


def _is_positive_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_nonnegative_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _image_dimensions(path: Path) -> tuple[int, int, str]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image_format = image.format
                width, height = image.size
                image.verify()
            with Image.open(path) as image:
                image.load()
    except (
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise DatasetValidationError(f"Image is not safely decodable: {path.name}") from error
    if image_format not in {"JPEG", "PNG"}:
        raise DatasetValidationError(f"Unsupported image format for {path.name}; use JPEG or PNG.")
    return width, height, image_format.lower()


def _required_url(info: dict[str, Any], key: str) -> str:
    value = info.get(key)
    if not isinstance(value, str):
        raise DatasetValidationError(f"COCO info.{key} must be an HTTP(S) URL.")
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise DatasetValidationError(f"COCO info.{key} must be an HTTP(S) URL.")
    return value


def validate_license_metadata(license_name: object, license_url: object) -> None:
    if not isinstance(license_name, str) or not license_name.strip():
        raise DatasetValidationError("License identifier must not be empty.")
    _required_url({"license_url": license_url}, "license_url")


def validate_coco(
    source_root: Path, annotation_file: Path, group_key: str = "match_id"
) -> ValidatedDataset:
    """Validate COCO boxes and resolve image paths without allowing traversal."""
    root = source_root.resolve(strict=True)
    if not root.is_dir():
        raise DatasetValidationError(f"Source root is not a directory: {source_root}")
    try:
        coco = json.loads(annotation_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetValidationError(f"Cannot read COCO JSON: {error}") from error
    if not isinstance(coco, dict):
        raise DatasetValidationError("COCO document must be a JSON object.")

    info = coco.get("info")
    if not isinstance(info, dict):
        raise DatasetValidationError("COCO info metadata is required.")
    for key in ("dataset_id", "dataset_version", "license"):
        if not isinstance(info.get(key), str) or not info[key].strip():
            raise DatasetValidationError(f"COCO info.{key} must be a non-empty string.")
    for key in ("source_url", "license_url"):
        _required_url(info, key)
    for key in ("dataset_id", "dataset_version"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", info[key]):
            raise DatasetValidationError(f"COCO info.{key} contains unsafe characters.")

    images = coco.get("images")
    annotations = coco.get("annotations")
    categories = coco.get("categories")
    if not isinstance(images, list) or not images:
        raise DatasetValidationError("COCO images must be a non-empty list.")
    if not isinstance(annotations, list):
        raise DatasetValidationError("COCO annotations must be a list.")
    if not isinstance(categories, list) or not categories:
        raise DatasetValidationError("COCO categories must be a non-empty list.")

    image_ids: set[int] = set()
    image_paths: dict[int, Path] = {}
    image_sha256: dict[int, str] = {}
    source_paths: set[Path] = set()
    for image in images:
        if not isinstance(image, dict) or not _is_positive_integer(image.get("id")):
            raise DatasetValidationError("Each image must have a unique positive integer id.")
        image_id = image["id"]
        if image_id in image_ids:
            raise DatasetValidationError(f"Duplicate image id: {image_id}")
        image_ids.add(image_id)
        name = image.get("file_name")
        if not isinstance(name, str) or not name or "\\" in name:
            raise DatasetValidationError(f"Image {image_id} has an invalid file_name.")
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or relative.as_posix() != name
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise DatasetValidationError(f"Image path is not a safe relative path: {name}")
        suffix = relative.suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png"}:
            raise DatasetValidationError(f"Image {name} must use a JPEG or PNG extension.")
        source = (root / Path(*relative.parts)).resolve(strict=True)
        if not source.is_relative_to(root) or not source.is_file():
            raise DatasetValidationError(f"Image is missing or outside source root: {name}")
        if source in source_paths:
            raise DatasetValidationError(f"Duplicate source image identity: {name}")
        source_paths.add(source)
        width, height = image.get("width"), image.get("height")
        if not _is_positive_integer(width) or not _is_positive_integer(height):
            raise DatasetValidationError(f"Image {name} has invalid COCO dimensions.")
        actual_width, actual_height, image_format = _image_dimensions(source)
        expected_format = "png" if suffix == ".png" else "jpeg"
        if image_format != expected_format or (actual_width, actual_height) != (width, height):
            raise DatasetValidationError(
                f"Image format or dimensions do not match COCO metadata: {name}"
            )
        image_sha256[image_id] = _sha256_file(source)
        group = image.get(group_key)
        if not isinstance(group, str) or not group.strip():
            raise DatasetValidationError(
                f"Image {name} must have a non-empty {group_key} for leakage-safe splits."
            )
        image_paths[image_id] = source

    category_ids: set[int] = set()
    category_names: set[str] = set()
    for category in categories:
        if not isinstance(category, dict) or not _is_nonnegative_integer(category.get("id")):
            raise DatasetValidationError(
                "Each category must have a unique non-negative integer id."
            )
        if category["id"] in category_ids:
            raise DatasetValidationError(f"Duplicate category id: {category['id']}")
        name = category.get("name")
        if not isinstance(name, str) or not name.strip():
            raise DatasetValidationError("Category names must be non-empty strings.")
        class_name = name.casefold()
        if class_name not in DETECTOR_CLASS_IDS:
            raise DatasetValidationError(
                f"Unsupported detector class {name!r}; use {', '.join(DETECTOR_CLASSES)}."
            )
        if class_name in category_names:
            raise DatasetValidationError("Category names must map to unique detector classes.")
        category_ids.add(category["id"])
        category_names.add(class_name)

    annotation_ids: set[int] = set()
    image_by_id = {image["id"]: image for image in images}
    for annotation in annotations:
        if not isinstance(annotation, dict) or not _is_positive_integer(annotation.get("id")):
            raise DatasetValidationError("Each annotation must have a unique positive integer id.")
        if annotation["id"] in annotation_ids:
            raise DatasetValidationError(f"Duplicate annotation id: {annotation['id']}")
        annotation_ids.add(annotation["id"])
        image_id = annotation.get("image_id")
        category_id = annotation.get("category_id")
        if not _is_positive_integer(image_id) or image_id not in image_ids:
            raise DatasetValidationError(
                f"Annotation {annotation['id']} references unknown image {image_id}."
            )
        if not _is_nonnegative_integer(category_id) or category_id not in category_ids:
            raise DatasetValidationError(
                f"Annotation {annotation['id']} references unknown category {category_id}."
            )
        bbox = annotation.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in bbox
            )
        ):
            raise DatasetValidationError(f"Annotation {annotation['id']} has an invalid bbox.")
        x, y, width, height = bbox
        image = image_by_id[image_id]
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > image["width"]
            or y + height > image["height"]
        ):
            raise DatasetValidationError(
                f"Annotation {annotation['id']} bbox is outside image bounds."
            )

    return ValidatedDataset(
        info=info,
        images=images,
        annotations=annotations,
        categories=sorted(
            categories,
            key=lambda category: DETECTOR_CLASS_IDS[category["name"].casefold()],
        ),
        image_paths=image_paths,
        image_sha256=image_sha256,
        group_key=group_key,
    )


def split_groups(
    dataset: ValidatedDataset,
    seed: int,
    ratios: dict[str, float],
) -> dict[str, list[dict[str, Any]]]:
    """Keep source groups and byte-identical image contents within one split."""
    splits = ("train", "val", "test")
    if set(ratios) != set(splits) or any(
        not math.isfinite(value) or value <= 0 for value in ratios.values()
    ):
        raise DatasetValidationError("Split ratios must be positive train, val, and test values.")
    if not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-8):
        raise DatasetValidationError("Train, val, and test split ratios must sum to 1.")

    parents: dict[str, str] = {}
    for image in dataset.images:
        parents.setdefault(image[dataset.group_key], image[dataset.group_key])

    def find(group: str) -> str:
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    def union(first: str, second: str) -> None:
        first_root, second_root = find(first), find(second)
        if first_root != second_root:
            lower, higher = sorted((first_root, second_root))
            parents[higher] = lower

    digest_groups: dict[str, str] = {}
    for image in dataset.images:
        group = image[dataset.group_key]
        digest = dataset.image_sha256[image["id"]]
        previous_group = digest_groups.setdefault(digest, group)
        union(group, previous_group)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for image in dataset.images:
        grouped[find(image[dataset.group_key])].append(image)
    if len(grouped) < 3:
        raise DatasetValidationError(
            "At least three distinct source groups after identical-image grouping "
            "are required for train/val/test splits."
        )

    group_names = sorted(grouped)
    random.Random(seed).shuffle(group_names)
    total_images = len(dataset.images)
    targets = {split: ratios[split] * total_images for split in splits}
    assigned: dict[str, list[str]] = {split: [] for split in splits}
    counts = dict.fromkeys(splits, 0)
    for index, group in enumerate(group_names):
        empty_splits = [split for split in splits if not assigned[split]]
        remaining_groups = len(group_names) - index
        if remaining_groups == len(empty_splits):
            destination = empty_splits[0]
        else:
            destination = max(
                splits,
                key=lambda split: (targets[split] - counts[split], -splits.index(split)),
            )
        assigned[destination].append(group)
        counts[destination] += len(grouped[group])

    return {
        split: [
            image
            for group in assigned[split]
            for image in sorted(grouped[group], key=lambda row: row["file_name"])
        ]
        for split in splits
    }


def _dataset_yaml_text(root_path: str) -> str:
    lines = [
        f"path: {json.dumps(root_path)}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    lines.extend(f"  {index}: {json.dumps(name)}" for index, name in enumerate(DETECTOR_CLASSES))
    return "\n".join(lines) + "\n"


def local_dataset_yaml_text(dataset_root: Path) -> str:
    """Render a local Ultralytics config without persisting machine-specific paths."""
    root = dataset_root.resolve(strict=True)
    if not root.is_dir():
        raise DatasetValidationError(f"Dataset root is not a directory: {dataset_root}")
    return _dataset_yaml_text(str(root))


def _tree_files(root: Path, kind: str) -> set[str]:
    if not root.is_dir():
        raise DatasetValidationError(f"Prepared {kind} directory is missing.")
    files: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise DatasetValidationError(f"Symlinks are not allowed in prepared {kind}: {path}")
        if path.is_file():
            files.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise DatasetValidationError(f"Unexpected entry in prepared {kind}: {path}")
    return files


def verify_prepared_dataset(dataset_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify exported files, checksums, portable config, and split isolation."""
    manifest_path = dataset_root / "dataset-manifest.json"
    split_path = dataset_root / "splits.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits = json.loads(split_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetValidationError(f"Cannot read prepared dataset manifests: {error}") from error
    if not isinstance(manifest, dict) or not isinstance(splits, dict):
        raise DatasetValidationError("Prepared dataset manifests must be JSON objects.")
    if manifest.get("detector_class_schema") != list(DETECTOR_CLASSES):
        raise DatasetValidationError("Prepared dataset detector class schema is invalid.")
    category_map = manifest.get("category_map")
    if not isinstance(category_map, dict) or not category_map:
        raise DatasetValidationError("Prepared dataset category map is malformed.")
    mapped_class_ids: set[int] = set()
    for raw_category_id, category in category_map.items():
        if (
            not isinstance(raw_category_id, str)
            or not raw_category_id.isdecimal()
            or not isinstance(category, dict)
        ):
            raise DatasetValidationError("Prepared dataset category map is malformed.")
        category_id = int(raw_category_id)
        class_name = category.get("name")
        class_id = category.get("class_id")
        if (
            not _is_nonnegative_integer(category_id)
            or str(category_id) != raw_category_id
            or not isinstance(class_name, str)
            or class_name not in DETECTOR_CLASS_IDS
            or not _is_nonnegative_integer(class_id)
            or class_id != DETECTOR_CLASS_IDS[class_name]
            or class_id in mapped_class_ids
        ):
            raise DatasetValidationError(
                "Prepared dataset category map does not match detector schema."
            )
        mapped_class_ids.add(class_id)
    if _sha256_file(split_path) != manifest.get("splits_sha256"):
        raise DatasetValidationError("Prepared dataset split manifest checksum does not match.")
    image_hashes = manifest.get("image_sha256")
    label_hashes = manifest.get("label_sha256")
    split_images = splits.get("images")
    if (
        not isinstance(image_hashes, dict)
        or not isinstance(label_hashes, dict)
        or not isinstance(split_images, dict)
    ):
        raise DatasetValidationError("Prepared dataset image manifests are malformed.")
    if set(split_images) != {"train", "val", "test"} or any(
        not isinstance(names, list) for names in split_images.values()
    ):
        raise DatasetValidationError("Prepared train/val/test split lists are malformed.")
    image_entries: list[str] = []
    expected_images: set[str] = set()
    expected_labels: set[str] = set()
    for split, names in split_images.items():
        for name in names:
            if not isinstance(name, str):
                raise DatasetValidationError("Prepared image names must be strings.")
            relative = PurePosixPath(name)
            if (
                relative.is_absolute()
                or relative.as_posix() != name
                or any(part in {"", ".", ".."} for part in relative.parts)
                or relative.suffix.lower() not in {".jpg", ".jpeg", ".png"}
            ):
                raise DatasetValidationError(f"Invalid image path in split manifest: {name}")
            entry = f"{split}/{name}"
            image_entries.append(entry)
            expected_images.add(entry)
            label_name = relative.with_suffix(".txt")
            expected_labels.add(f"{split}/{label_name.as_posix()}")
    if len(image_entries) != len(expected_images) or len(expected_labels) != len(image_entries):
        raise DatasetValidationError("An image or label appears more than once in the splits.")
    if expected_images != set(image_hashes) or expected_images != set(label_hashes):
        raise DatasetValidationError("Prepared file lists and checksum manifests do not match.")
    content_splits: dict[str, str] = {}
    for entry, digest in image_hashes.items():
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise DatasetValidationError(f"Invalid image checksum for {entry}.")
        split = entry.split("/", 1)[0]
        previous_split = content_splits.setdefault(digest, split)
        if previous_split != split:
            raise DatasetValidationError("Identical image contents cross dataset splits.")
    for kind, checksums in (("images", image_hashes), ("labels", label_hashes)):
        expected = expected_images if kind == "images" else expected_labels
        actual = _tree_files(dataset_root / kind, kind)
        if actual != expected:
            raise DatasetValidationError(
                f"Unexpected or missing files in prepared {kind} directory."
            )
        for relative_name, expected_hash in checksums.items():
            relative = PurePosixPath(relative_name)
            target = relative.with_suffix(".txt") if kind == "labels" else relative
            path = (dataset_root / kind / Path(*target.parts)).resolve(strict=True)
            if not path.is_relative_to(dataset_root.resolve()) or not path.is_file():
                raise DatasetValidationError(f"Prepared {kind} path is invalid: {relative_name}")
            if _sha256_file(path) != expected_hash:
                raise DatasetValidationError(
                    f"Prepared {kind} checksum does not match: {relative_name}"
                )
    dataset_yaml = dataset_root / "dataset.yaml"
    if _sha256_file(dataset_yaml) != manifest.get("dataset_yaml_sha256") or dataset_yaml.read_text(
        encoding="utf-8"
    ) != _dataset_yaml_text("."):
        raise DatasetValidationError("Prepared portable dataset YAML is invalid.")
    return manifest, splits


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def prepare_dataset(
    source_root: Path,
    annotation_file: Path,
    output_root: Path,
    *,
    seed: int = 0,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_key: str = "match_id",
) -> Path:
    """Create an immutable, versioned YOLO export from a validated COCO source."""
    dataset = validate_coco(source_root, annotation_file, group_key)
    splits = split_groups(
        dataset,
        seed,
        {"train": train_ratio, "val": val_ratio, "test": test_ratio},
    )
    labels_by_image: dict[int, list[str]] = defaultdict(list)
    categories = dataset.categories
    category_to_index = {
        category["id"]: DETECTOR_CLASS_IDS[category["name"].casefold()] for category in categories
    }
    image_by_id = {image["id"]: image for image in dataset.images}
    for annotation in dataset.annotations:
        image = image_by_id[annotation["image_id"]]
        x, y, width, height = annotation["bbox"]
        labels_by_image[annotation["image_id"]].append(
            "{:d} {:.8f} {:.8f} {:.8f} {:.8f}".format(
                category_to_index[annotation["category_id"]],
                (x + width / 2) / image["width"],
                (y + height / 2) / image["height"],
                width / image["width"],
                height / image["height"],
            )
        )

    dataset_id = dataset.info["dataset_id"]
    dataset_version = dataset.info["dataset_version"]
    output_root = output_root.expanduser().resolve()
    destination = output_root / dataset_id / dataset_version
    source = source_root.resolve(strict=True)
    if destination.exists():
        raise DatasetValidationError(f"Dataset version already exists: {destination}")
    if destination.is_relative_to(source):
        raise DatasetValidationError("Output directory must not be inside the source dataset.")

    output_root.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent if destination.parent.exists() else output_root,
        prefix=f".{dataset_version}.",
    ) as temporary:
        stage = Path(temporary)
        image_hashes: dict[str, str] = {}
        label_hashes: dict[str, str] = {}
        for split_name, images in splits.items():
            seen_labels: set[str] = set()
            for image in images:
                source_image = dataset.image_paths[image["id"]]
                relative = PurePosixPath(image["file_name"])
                stem = str(relative.with_suffix(".txt"))
                if stem in seen_labels:
                    raise DatasetValidationError(
                        f"Image filenames collide after YOLO label conversion: {stem}"
                    )
                seen_labels.add(stem)
                image_target = stage / "images" / split_name / Path(*relative.parts)
                label_path = Path(*relative.with_suffix(".txt").parts)
                label_target = stage / "labels" / split_name / label_path
                image_target.parent.mkdir(parents=True, exist_ok=True)
                label_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_image, image_target)
                labels = sorted(labels_by_image[image["id"]])
                label_target.write_text(
                    "\n".join(labels) + ("\n" if labels else ""), encoding="utf-8"
                )
                relative_name = f"{split_name}/{image['file_name']}"
                copied_hash = _sha256_file(image_target)
                if copied_hash != dataset.image_sha256[image["id"]]:
                    raise DatasetValidationError(
                        f"Source image changed while preparing dataset: {image['file_name']}"
                    )
                image_hashes[relative_name] = copied_hash
                label_hashes[relative_name] = _sha256_file(label_target)
        _write_json(
            stage / "splits.json",
            {
                "seed": seed,
                "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
                "group_key": group_key,
                "groups": {
                    split: sorted({image[dataset.group_key] for image in images})
                    for split, images in splits.items()
                },
                "images": {
                    split: [image["file_name"] for image in images]
                    for split, images in splits.items()
                },
            },
        )
        split_hash = _sha256_file(stage / "splits.json")
        dataset_yaml = stage / "dataset.yaml"
        dataset_yaml.write_text(_dataset_yaml_text("."), encoding="utf-8")
        _write_json(
            stage / "dataset-manifest.json",
            {
                "schema_version": 1,
                "dataset_id": dataset_id,
                "dataset_version": dataset_version,
                "source": {
                    "url": dataset.info["source_url"],
                    "annotations_sha256": _sha256_file(annotation_file),
                    "license": dataset.info["license"],
                    "license_url": dataset.info["license_url"],
                },
                "canonical_format": "COCO 1.0",
                "training_format": "Ultralytics YOLO detection",
                "detector_class_schema": list(DETECTOR_CLASSES),
                "category_map": {
                    str(category["id"]): {
                        "class_id": DETECTOR_CLASS_IDS[category["name"].casefold()],
                        "name": category["name"].casefold(),
                    }
                    for category in categories
                },
                "image_count": len(dataset.images),
                "annotation_count": len(dataset.annotations),
                "image_sha256": image_hashes,
                "label_sha256": label_hashes,
                "dataset_yaml_sha256": _sha256_file(dataset_yaml),
                "splits_sha256": split_hash,
                "groups": {
                    split: sorted({image[dataset.group_key] for image in images})
                    for split, images in splits.items()
                },
                "code_revision": subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parents[2],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip(),
                "created_at": datetime.now(UTC).isoformat(),
            },
        )
        stage.replace(destination)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Root containing source images.")
    parser.add_argument("--annotations", type=Path, required=True, help="COCO instances JSON file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".data/ml-datasets"),
        help="Output root; dataset ID and version are appended.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--group-key", default="match_id")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    destination = prepare_dataset(
        args.source,
        args.annotations,
        args.output,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        group_key=args.group_key,
    )
    print(f"Prepared dataset: {destination}")


if __name__ == "__main__":
    main()
