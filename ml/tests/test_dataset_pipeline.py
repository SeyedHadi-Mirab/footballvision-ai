import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from ml.scripts.prepare_dataset import (
    DETECTOR_CLASSES,
    DatasetValidationError,
    local_dataset_yaml_text,
    prepare_dataset,
    split_groups,
    validate_coco,
    verify_prepared_dataset,
)


def _coco_fixture(tmp_path: Path, group_count: int = 6) -> tuple[Path, Path, dict]:
    source = tmp_path / "source"
    source.mkdir()
    images = []
    annotations = []
    for index in range(group_count):
        name = f"frames/frame-{index}.png"
        image_path = source / name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (2, 2), (index, index * 17, 255 - index)).save(image_path)
        images.append(
            {
                "id": index + 1,
                "file_name": name,
                "width": 2,
                "height": 2,
                "match_id": f"match-{index}",
            }
        )
        annotations.append(
            {
                "id": index + 1,
                "image_id": index + 1,
                "category_id": 0,
                "bbox": [0, 0, 2, 2],
            }
        )
    coco = {
        "info": {
            "dataset_id": "test-football",
            "dataset_version": "v1",
            "source_url": "https://example.test/dataset",
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
        },
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 3, "name": "player"},
            {"id": 2, "name": "goalkeeper"},
            {"id": 1, "name": "referee"},
            {"id": 0, "name": "ball"},
        ],
    }
    annotation_file = tmp_path / "annotations.json"
    annotation_file.write_text(json.dumps(coco), encoding="utf-8")
    return source, annotation_file, coco


def test_prepare_dataset_exports_yolo_and_records_grouped_splits(tmp_path: Path) -> None:
    source, annotations, _ = _coco_fixture(tmp_path)

    output = prepare_dataset(source, annotations, tmp_path / "prepared", seed=11)

    manifest = json.loads((output / "dataset-manifest.json").read_text())
    split_manifest = json.loads((output / "splits.json").read_text())
    assert manifest["source"]["license"] == "CC-BY-4.0"
    assert manifest["detector_class_schema"] == list(DETECTOR_CLASSES)
    assert manifest["category_map"]["0"] == {"class_id": 3, "name": "ball"}
    assert manifest["image_count"] == 6
    assert split_manifest["seed"] == 11
    assert all(split_manifest["groups"][split] for split in ("train", "val", "test"))
    assert sum(map(len, split_manifest["images"].values())) == 6
    assert (output / "dataset.yaml").is_file()
    for split, names in split_manifest["images"].items():
        for name in names:
            label = output / "labels" / split / Path(name).with_suffix(".txt")
            assert label.read_text() == "3 0.50000000 0.50000000 1.00000000 1.00000000\n"
    assert 'path: "."' in (output / "dataset.yaml").read_text()


def test_split_groups_is_reproducible_and_never_splits_a_match(tmp_path: Path) -> None:
    source, annotations, _ = _coco_fixture(tmp_path)
    dataset = validate_coco(source, annotations)
    first = split_groups(dataset, 23, {"train": 0.7, "val": 0.15, "test": 0.15})
    second = split_groups(dataset, 23, {"train": 0.7, "val": 0.15, "test": 0.15})

    assert first == second
    groups = [{image["match_id"] for image in images} for images in first.values()]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_identical_image_contents_are_kept_in_the_same_split(tmp_path: Path) -> None:
    source, annotations, _ = _coco_fixture(tmp_path)
    (source / "frames/frame-1.png").write_bytes((source / "frames/frame-0.png").read_bytes())
    output = prepare_dataset(source, annotations, tmp_path / "prepared", seed=29)
    splits = json.loads((output / "splits.json").read_text())["images"]
    split_by_name = {name: split for split, names in splits.items() for name in names}

    assert split_by_name["frames/frame-0.png"] == split_by_name["frames/frame-1.png"]


def test_prepare_dataset_refuses_to_overwrite_a_version(tmp_path: Path) -> None:
    source, annotations, _ = _coco_fixture(tmp_path)
    output_root = tmp_path / "prepared"
    prepare_dataset(source, annotations, output_root)

    with pytest.raises(DatasetValidationError, match="already exists"):
        prepare_dataset(source, annotations, output_root)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda coco: coco["annotations"][0].update(bbox=[0, 0, 3, 1]), "outside image bounds"),
        (lambda coco: coco["images"][0].pop("match_id"), "match_id"),
        (lambda coco: coco["info"].pop("license_url"), "license_url"),
    ],
)
def test_validate_coco_rejects_bad_boxes_groups_and_license_metadata(
    tmp_path: Path, change, message: str
) -> None:
    source, annotation_file, coco = _coco_fixture(tmp_path)
    change(coco)
    annotation_file.write_text(json.dumps(coco), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match=message):
        validate_coco(source, annotation_file)


def test_validate_coco_rejects_traversal_paths(tmp_path: Path) -> None:
    source, annotation_file, coco = _coco_fixture(tmp_path)
    coco["images"][0]["file_name"] = "../outside.png"
    annotation_file.write_text(json.dumps(coco), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="safe relative path"):
        validate_coco(source, annotation_file)


def test_validate_coco_rejects_image_extension_that_disagrees_with_file_format(
    tmp_path: Path,
) -> None:
    source, annotation_file, coco = _coco_fixture(tmp_path)
    original = source / "frames/frame-0.png"
    renamed = source / "frames/frame-0.jpg"
    original.rename(renamed)
    coco["images"][0]["file_name"] = "frames/frame-0.jpg"
    annotation_file.write_text(json.dumps(coco), encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="format or dimensions"):
        validate_coco(source, annotation_file)


def test_validate_coco_rejects_non_decodable_image(tmp_path: Path) -> None:
    source, annotation_file, _ = _coco_fixture(tmp_path)
    (source / "frames/frame-0.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    with pytest.raises(DatasetValidationError, match="not safely decodable"):
        validate_coco(source, annotation_file)


def test_split_groups_requires_three_distinct_source_groups(tmp_path: Path) -> None:
    source, annotations, _ = _coco_fixture(tmp_path, group_count=2)
    dataset = validate_coco(source, annotations)

    with pytest.raises(DatasetValidationError, match="At least three"):
        split_groups(dataset, 0, {"train": 0.7, "val": 0.15, "test": 0.15})


def test_verify_prepared_dataset_rejects_modified_exported_image(tmp_path: Path) -> None:
    source, annotations, _ = _coco_fixture(tmp_path)
    output = prepare_dataset(source, annotations, tmp_path / "prepared")
    manifest = json.loads((output / "splits.json").read_text())
    split = next(name for name, images in manifest["images"].items() if images)
    image = manifest["images"][split][0]
    (output / "images" / split / image).write_bytes(b"modified")

    with pytest.raises(DatasetValidationError, match="checksum does not match"):
        verify_prepared_dataset(output)


def test_verify_prepared_dataset_rejects_modified_exported_label(tmp_path: Path) -> None:
    source, annotations, _ = _coco_fixture(tmp_path)
    output = prepare_dataset(source, annotations, tmp_path / "prepared")
    split_manifest = json.loads((output / "splits.json").read_text())
    split = next(name for name, images in split_manifest["images"].items() if images)
    image = split_manifest["images"][split][0]
    label = output / "labels" / split / Path(image).with_suffix(".txt")
    label.write_text("0 0.1 0.1 0.2 0.2\n")

    with pytest.raises(DatasetValidationError, match="labels checksum does not match"):
        verify_prepared_dataset(output)


@pytest.mark.parametrize(
    ("kind", "relative_path", "contents"),
    [
        ("images", "train/unlisted.png", b"unexpected image"),
        ("labels", "train/unlisted.txt", b"0 0.5 0.5 1 1\n"),
    ],
)
def test_verify_prepared_dataset_rejects_unexpected_files(
    tmp_path: Path, kind: str, relative_path: str, contents: bytes
) -> None:
    source, annotations, _ = _coco_fixture(tmp_path)
    output = prepare_dataset(source, annotations, tmp_path / "prepared")
    extra = output / kind / relative_path
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_bytes(contents)

    with pytest.raises(DatasetValidationError, match=f"prepared {kind}"):
        verify_prepared_dataset(output)


def test_prepared_dataset_config_is_portable_and_regenerates_local_root(tmp_path: Path) -> None:
    source, annotations, _ = _coco_fixture(tmp_path)
    output = prepare_dataset(source, annotations, tmp_path / "prepared")
    moved = tmp_path / "another-computer" / "dataset"
    moved.parent.mkdir()
    shutil.copytree(output, moved)
    shutil.rmtree(output)

    manifest, _ = verify_prepared_dataset(moved)
    local_config = local_dataset_yaml_text(moved)

    assert manifest["dataset_yaml_sha256"]
    assert f"path: {json.dumps(str(moved.resolve()))}" in local_config
    assert 'path: "' + str(output.resolve()) + '"' not in local_config
