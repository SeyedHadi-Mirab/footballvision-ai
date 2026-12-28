# Football Dataset, Model, and Training Recommendations

Status: research only; issue #2 implementation is blocked by #1.

This document recommends a reproducible dataset and detector workflow for the
single-camera football analysis release. It does not define or modify shared
API, worker, or artifact contracts.

## Summary

- Use one canonical in-repository annotation format: **COCO 1.0 JSON** for
  object boxes and keypoints.
- Export canonical data to **Ultralytics YOLO text files** for training.
- Start with a public, permissively licensed **Roboflow football-player
  dataset** for a transfer-learning bootstrap.
- Build a product dataset from match footage only after acquiring source
  rights, with classes `person` subtypes or separate classes chosen explicitly:
  `player`, `goalkeeper`, `referee`, and `ball`.
- Select **YOLO11n** as the first 6 GB VRAM candidate. Keep **YOLOv8n** as
  the compatibility baseline.
- Use 640 px training, AMP, and an initial batch size of 4 on RTX 4050 6 GB;
  profile 8 px steps before raising batch size or resolution.
- Record every run with immutable dataset and code revisions, device,
  hyperparameters, split IDs, metrics, and artifact checksums.

## 1. Candidate datasets

| Dataset | Use | Annotation / task | Licensing and access | Recommendation |
|---|---|---|---|---|
| Roboflow football-player detection datasets | Transfer-learning bootstrap and format smoke tests | YOLO-family exports or COCO; typically player, goalkeeper, referee, and ball classes | Individual dataset pages set the license and terms. Prefer datasets explicitly marked CC BY 4.0 or a compatible permissive license. | Primary bootstrap candidate, subject to reviewing the exact dataset card |
| DFL Bundesliga Data Shootout / DFL-Bundesliga data | Ball and player detection research | Bounding-box football footage; source details vary by Kaggle package | Historically published for a Kaggle competition. Verify the current competition/data terms and do not assume unrestricted commercial use. | Secondary candidate for ball/player bootstrapping |
| SoccerNet / SoccerNet Game State Reconstruction | Long-form match context, tracking, re-identification, and downstream evaluation | Match videos, action labels, tracking or game-state annotations depending on release | Research/challenge terms apply; obtain and retain the applicable terms before downloading or publishing derivatives. | Important long-term evaluation source, not a first detector dataset |
| ISSIA-CNR Soccer | Multi-camera player tracking research | Tracking/position data and broadcast-style material; exact package and annotations vary | Often described for academic research, but confirm the current redistribution and commercial terms. | Evaluation candidate for tracking; not a default redistributable source |
| Custom match footage | Production quality, target-domain distribution, team separation, pitch calibration | COCO boxes/keypoints, YOLO text export, and tracking sequences | Source rights, player consent, venue terms, and privacy requirements must be verified for the actual footage | Required for useful final-domain evaluation |

Dataset size, frame count, and class coverage must be captured from the
specific immutable version selected. Do not rely on a dataset card summary
after filtering or augmentation.

### Dataset selection rules

1. Reject datasets whose license or terms are missing, ambiguous, or incompatible
   with the project's intended use.
2. Prefer data with a clear provenance URL, fixed release/version, and a
   machine-readable license.
3. Separate footage by match and camera before splitting. Never place frames
   from one continuous clip in multiple splits.
4. Use temporal holdout splitting: train on earlier matches or sequences and
   evaluate on unseen matches and, ideally, unseen venues/cameras.
5. Preserve source footage outside Git. Only commit manifests, split lists,
   annotation schemas, and small synthetic fixtures.
6. Before using derivatives in a model release, verify whether the source terms
   permit redistribution of trained weights or require attribution.

## 2. Annotation formats

### Canonical format

Use **COCO 1.0 JSON** as the canonical object-detection format:

- `images`: immutable image identity and dimensions
- `annotations`: `image_id`, `category_id`, `bbox`, `iscrowd`, optional
  segmentation or keypoints
- `categories`: stable numeric IDs and names
- top-level dataset metadata including source, license, version, and provenance

The canonical format should be normalized before use: one class schema,
consistent numeric category IDs, valid file references, valid boxes, and no
duplicate image IDs.

### Training export

Export normalized annotations to **Ultralytics YOLO text**:

```text
<class_id> <center_x> <center_y> <width> <height>
```

Coordinates are normalized to `[0, 1]`. Keep the category-name-to-ID mapping in
the dataset manifest. The export is derived data; COCO remains the source of
truth for import validation and re-export.

### Tracking

For tracking, represent sequences separately and include stable track IDs.
Useful sequence-level formats include MOTChallenge-style files
(`frame, id, left, top, width, height, confidence, class, visibility`) and
COCO-style sequence metadata. Do not infer stable identities from independent
detector frame annotations.

### Pitch/keypoint annotations

If pitch calibration is added later, use COCO keypoints for named pitch landmarks
or line intersections. Keep the keypoint skeleton and IDs in the dataset
manifest. Tracking, detection, and calibration annotations should be layered
over immutable image IDs, not duplicated as separate incompatible datasets.

## 3. Validation and dataset lineage

An import should reject or report:

- unsupported or malformed JSON
- missing images or out-of-range dimensions
- boxes outside image bounds or with zero/negative area
- unknown category names or category-ID drift
- duplicate image IDs or duplicate source-image identities
- train/validation/test overlap by source file, match, or temporal sequence
- missing source license and provenance
- annotations that mix incompatible class schemas

For a published dataset version, record at least:

- `dataset_id`
- `dataset_version`
- immutable source URIs or checked-in manifest references
- content SHA-256 manifest
- source license and terms URL
- canonical format and schema version
- class mapping
- split definitions and split seed
- preprocessing and augmentation versions
- code revision
- creation timestamp and creator

Do not commit the raw footage or large label archives. A small synthetic fixture
may include generated frames and annotations for offline CPU smoke tests.

## 4. Model selection

### Recommended starting point

**YOLO11n** is the preferred first model for this hardware:

- optimized for low-latency object detection
- sufficiently small for frequent 640 px RTX 4050 6 GB experiments
- likely to transfer well for player, referee, goalkeeper, and ball classes
- exportable to formats that can be integrated by a future inference worker

Run a controlled comparison with **YOLOv8n** before declaring either winner.
YOLOv8n is useful as a compatibility and reproducibility baseline because it is
widely supported and may simplify older Ultralytics deployments.

### Deferred alternatives

- **YOLO11s / YOLOv8s**: evaluate only after the n model has a stable transfer
  setup; likely require lower batch size or resolution on 6 GB.
- **RT-DETR variants**: only after YOLO baselines establish throughput and
  accuracy targets; transformer training is less certain on memory-constrained
  hardware.
- **Two-stage detectors**: not a first priority for real-time single-camera
  analysis.
- **Dedicated ball detector**: consider as a separate specialist model only if
  a general ball class remains unstable; it requires additional packaging,
  coordination, and linearly independent evaluation.

### Licensing

Ultralytics YOLO software is distributed under **AGPL-3.0** for community use,
with commercial licensing available from Ultralytics for deployments that
cannot comply with AGPL requirements. The license of a selected dataset and
the downstream model artifact must be checked independently: dataset terms can
be more restrictive than the training code or framework.

Before implementation or any model release:

1. record the exact Ultralytics and framework versions;
2. confirm whether AGPL-3.0 compatibility matches the project's distribution
   plan;
3. review each source dataset's current license and terms;
4. document whether a model or derived weight is redistributable;
5. obtain project or legal approval for a commercial deployment.

## 5. RTX 4050 training configuration

The RTX 4050 has 6 GB of VRAM. The Laptop GPU and Desktop GPU variants both use
the same 6 GB constraint, but laptop power limits can reduce sustained
throughput. The following is a conservative starting profile, not a claim that
it has been benchmarked.

| Setting | Starting value | Reason |
|---|---:|---|
| Image size | 640 | Standard Ultralytics resolution and a small-ball compromise |
| Batch | 4 | Conservative for 6 GB; may be raised only after profiling |
| AMP | enabled | Uses Tensor Cores and typically reduces memory/compute cost |
| Cache | `false` | Avoids consuming host RAM/disk with a large cached dataset |
| Workers | 4 to 8 | Start at 4; tune only after checking CPU/disk saturation |
| Epochs | 100 to 300 | Stop with validation patience rather than using a fixed blind maximum |
| Patience | 30 to 50 | Avoid overfitting by stopping when validation stalls |
| Optimizer | AdamW | Stable transfer-learning default for this scale |
| Base learning rate | 0.001 | Controlled starting value; tune after the baseline is stable |
| Warmup | 3 epochs | Reduces early collapse in transfer learning |
| Weight decay | 0.0005 | Standard baseline |
| Mosaic | enabled, disabled for final 10 epochs | Preserves small-object and temporal context during transfer |
| Multi-scale | disabled initially | Avoid unpredictable extra VRAM and batch-time variance |
| Augmentation | moderate geometric/color changes | No aggressive cutoff/shear/crop until validation is established |

### Profiling sequence

1. CPU smoke test with a 1- or 2-image synthetic fixture.
2. GPU batch-size probe at 640 with batch 1, 2, 4, and then 8, stopping at the
   largest stable value.
3. Train YOLO11n and YOLOv8n with identical datasets, split, seed, and epochs.
4. Report peak VRAM and wall time; do not increase resolution merely to improve
   one validation metric.

Example Ultralytics-style intent:

```yaml
model: yolo11n.pt
data: manifest://dataset-version
epochs: 300
patience: 50
imgsz: 640
batch: 4
amp: true
cache: false
workers: 4
optimizer: AdamW
lr0: 0.001
cos_lr: true
mosaic: 1.0
close_mosaic: 10
seed: 0
device: 0
```

The `manifest://` syntax is illustrative for a future importer and is not a
current repository contract. The actual implementation should validate this
configuration against a versioned schema agreed by ML and Backend.

## 6. Training and evaluation protocol

### Splits

Use fixed, reproducible split manifests:

- **train**: fitting only
- **validation**: hyperparameter and early-stopping decisions
- **test**: one final evaluation after configuration selection

Create split manifests with the seed and source-match boundaries. Report image,
clip, match, and class counts. Never tune on test data.

### Metrics

Report task-appropriate metrics:

- mAP@50
- mAP@50-95
- precision and recall
- class-level AP
- per-match false positives and false negatives
- small-object recall for the ball
- throughput: FPS and latency on the agreed GPU
- peak VRAM

For tracking, add MOTA/MOTP, IDF1, HOTA, ID switches, and fragmentations. For
ball tracking, report temporal gaps and track stability instead of only box AP.

### Failure analysis

Report at least:

- image conditions: stadium, weather, broadcast angle, resolution
- class imbalance
- occlusions and crowding
- ball visibility and scale
- team-kit confusion
- referee/player class confusion
- cross-camera and cross-match generalization

## 7. Proposed run record

Every training run should emit a manifest with:

```text
run_id
code_revision
dataset_id
dataset_version
dataset_manifest_sha256
split_manifest_sha256
model_architecture
pretrained_checkpoint_version
license_decision
framework_versions
python_platform
selected_device
peak_vram_mb
hyperparameters
random_seed
start_time
end_time
metrics
artifacts
```

Artifacts should remain outside Git and include the model file, export metadata,
metrics, plots, configuration, split manifest, and license/provenance
documentation. Public or private artifact URIs must be authorized and signed
only where required.

## 8. Recommended implementation slice

After #1 establishes shared tooling, implement this slice in order:

1. COCO import and manifest/hash validation.
2. Train/validation/test split generation and overlap checks.
3. Synthetic CPU smoke fixture.
4. YOLO text export and YOLO11n baseline training.
5. Configurable CUDA training and run manifest generation.
6. mAP, precision/recall, VRAM, latency, and class-level reporting.
7. YOLOv8n comparison on the same frozen test split.
8. Artifact packaging and publication through the agreed shared contract.

## Sources

- Ultralytics YOLO11 model documentation:
  <https://docs.ultralytics.com/models/yolo11/>
- Ultralytics training configuration:
  <https://docs.ultralytics.com/modes/train/>
- Ultralytics dataset format and COCO/YOLO guidance:
  <https://docs.ultralytics.com/datasets/detect/>
- Ultralytics licensing FAQ:
  <https://docs.ultralytics.com/help/FAQ/#what-is-the-license-of-ultralytics-software>
- SoccerNet official project:
  <https://www.soccer-net.org/>
- SoccerNet Game State Reconstruction:
  <https://github.com/SoccerNet/sn-gamestate>
- Roboflow Universe football datasets:
  <https://universe.roboflow.com/search?q=football>
- DFL Bundesliga Data Shootout:
  <https://www.kaggle.com/competitions/dfl-bundesliga-data-shootout>
- ISSIA-CNR Soccer Dataset:
  <https://www.bmva.org/datasets/ISSIA-CNR/>
- COCO dataset format:
  <https://cocodataset.org/#format-data>
- MOT Challenge format:
  <https://motchallenge.net/instructions/>

License and terms URLs are part of the dataset-review step. This document is
not a legal determination; each specific source release and Ultralytics package
must be reviewed before access or redistribution.
