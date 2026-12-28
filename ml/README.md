# Dataset preparation and YOLO training

These scripts turn a locally supplied COCO detection dataset into a versioned
Ultralytics YOLO dataset, fine-tune supported YOLO checkpoints, and evaluate a
trained model on the held-out test split. They do not download datasets. Dataset
exports, training runs, checkpoints, and evaluation reports default under
`.data/`, which is ignored by Git.

## Dataset input and license review

Use COCO detection JSON with `images`, `annotations`, and `categories`. The
top-level `info` object must include `dataset_id`, `dataset_version`,
`source_url`, `license`, and `license_url`. Each image needs a unique positive
integer `id`, a relative JPEG/PNG `file_name`, matching `width` and `height`,
and a non-empty `match_id` (or the selected `--group-key`). The group value
must identify the match or source sequence, not an individual frame: the split
builder keeps each group wholly within one split. Category IDs may start at
zero, as permitted by COCO; they are mapped by class name, not treated as YOLO
indices.

## Detector class schema

The Computer Vision review found no detector implementation or existing class
contract in the worker yet. ML and CV agree on this target four-class schema,
which keeps YOLO indices stable even when COCO category IDs are zero-based or
appear in a different order:

| YOLO class ID | COCO category name | Meaning |
|---:|---|---|
| 0 | `player` | Field player; team identity is separate metadata |
| 1 | `goalkeeper` | Distinct only when labels reliably identify the role |
| 2 | `referee` | Referee, separate from player |
| 3 | `ball` | Ball |

COCO categories may be a subset of these names; prepared YOLO configs always
retain the fixed four-name mapping. Unsupported or ambiguous labels such as
`person` are rejected rather than silently relabeled. If the source cannot
reliably distinguish a goalkeeper, annotate that instance as `player` instead
of guessing. The schema does not encode team identity.

Before importing data, review the exact dataset release and its terms. Do not
assume a dataset found through a search or a general project page permits
commercial use, derivative weights, or redistribution. Preserve attribution
and usage restrictions in the source metadata; do not use footage without
rights and any required consent. For example, a dataset with unknown or
incompatible terms must not be used just because its annotations validate.

The importer rejects unsafe or missing image paths, corrupt or undecodable
images, unsupported image formats, dimension mismatches, invalid or
out-of-bounds boxes, unsupported classes, missing provenance/license metadata,
duplicate IDs, and missing split groups. It hashes image contents and joins
matches containing identical images before splitting, preventing byte-identical
frames from crossing split boundaries. It exports normalized YOLO labels,
image copies, the fixed class map, SHA-256 manifests, and deterministic split
membership. Pillow performs full image verification and pixel decoding (not
header-only inspection); Pillow is MIT-CMU licensed.

Prepared `dataset.yaml` files use a portable relative root. Before training or
evaluation, the scripts verify the manifest, exact image/label file sets,
checksums, and split isolation, then generate a fresh local YAML path. Moving a
prepared dataset between machines therefore does not retain the old machine's
absolute path. Output dataset versions are write-once; choose a new
`dataset_version` to prepare changed source data.

```bash
python -m ml.scripts.prepare_dataset \
  --source /path/to/authorized/images \
  --annotations /path/to/annotations.json \
  --output .data/ml-datasets \
  --seed 0 \
  --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 \
  --group-key match_id
```

At least three distinct matches/sequences are required. The ratios are
approximate image-count targets; whole groups are never split. Inspect
`splits.json` before training, especially for class balance and match coverage.
The test split is reserved for final evaluation and is not passed to fitting
or validation-based early stopping.

## Fine-tuning

Install a Python/PyTorch build appropriate for the local machine and a reviewed
Ultralytics release before running training. Ultralytics community software is
AGPL-3.0; confirm that this license and the intended deployment/distribution
model are compatible, or obtain the appropriate commercial license. The exact
license for pretrained weights is a separate check: inspect the selected
checkpoint's current terms and pass the exact license identifier and terms URL.
The scripts require an explicit `--license-reviewed` confirmation and record
the supplied license metadata. This is an operator attestation, not legal
advice or an automated license approval.

The initial RTX 4050 6 GB profile is YOLO11n, 640 px, batch 4, AMP, 100 epochs,
AdamW, learning rate 0.001, and four data workers. It is a conservative starting
point, not a measured benchmark. YOLOv8n is available as a baseline; the small
variants are provided for controlled experiments and may exceed 6 GB depending
on data and runtime. Lower batch size or resolution if CUDA memory is exhausted.
Training loads the selected Ultralytics checkpoint when invoked, which may
download model weights; no weights are checked into this repository.

```bash
python -m ml.scripts.train_yolo \
  --dataset .data/ml-datasets/football-training/v1 \
  --model yolo11n.pt \
  --imgsz 640 --batch 4 --lr 0.001 --epochs 100 \
  --device 0 \
  --pretrained-license 'REVIEWED LICENSE' \
  --pretrained-license-url 'https://example.test/terms' \
  --license-reviewed
```

Available model choices are `yolo11n.pt`, `yolo11s.pt`, `yolov8n.pt`, and
`yolov8s.pt`. Image size must be a positive multiple of 32. Batch, epochs,
learning rate, patience, workers, seed, device, and AMP can be changed through
CLI options. Use `--device cpu` for local CPU runs and `--no-amp` to disable
automatic mixed precision.

Every new run directory contains `run-manifest.json` with dataset/split/config
hashes, code revision, model selection, the initial pretrained checkpoint's
actual SHA-256, exact installed dependency versions, the `uv.lock` checksum,
hyperparameters, device, license metadata, status, metrics, and best-checkpoint
checksum. Training failures are recorded and re-raised. Do not edit or reuse an
existing run directory.

## Test-split evaluation

Evaluation is a separate step and explicitly requests `split=test`; it refuses
an empty test set. It reports mAP@50, mAP@50-95, precision, recall, per-class
AP, and the evaluator's per-image timing, plus checksums and dataset/model
provenance. FPS/latency and peak VRAM depend on the target machine; training
records peak CUDA allocation when available, while evaluation records the
timing values emitted by Ultralytics.

```bash
python -m ml.scripts.evaluate_yolo \
  --dataset .data/ml-datasets/football-training/v1 \
  --weights .data/ml-runs/<run-id>/weights/best.pt \
  --output .data/ml-evaluations/<run-id>-test.json \
  --imgsz 640 --batch 4 --device 0 \
  --pretrained-license 'REVIEWED LICENSE' \
  --pretrained-license-url 'https://example.test/terms'
```

No large dataset was downloaded and no model was trained as part of this
implementation. Run evaluation only after training with approved data and
weights; do not tune against the test metrics.

## Offline tests

The tests generate real, decodable synthetic PNGs and COCO annotations, and use
mocked model calls for CPU orchestration. They require no dataset, pretrained
weights, GPU, or Ultralytics installation. They do not claim a detector was
trained.

```bash
uv sync --group dev
uv run pytest ml/tests
```
