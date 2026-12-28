# Detection and tracking stages

`YoloDetector` wraps an Ultralytics-compatible pretrained YOLO model and
returns typed `FrameDetections` in absolute pixel coordinates. Configure a
lower `class_confidence_thresholds={"ball": ...}` for small/distant footballs
and increase `image_size` when the source resolution contains very small
players or balls. These are tuning controls, not accuracy guarantees.

## Optional runtime dependencies

The worker's shared dependency manifest intentionally remains unchanged.
Install these optional video-inference dependencies into a Python 3.11
environment from the repository root. The following pinned versions are a
reproducible baseline; use the CPU **or** CUDA PyTorch command, not both:

```sh
uv venv .venv --python 3.11

# CPU-only PyTorch:
uv pip install --python .venv/bin/python "torch==2.5.1" \
  --index-url https://download.pytorch.org/whl/cpu

# Or CUDA 12.1 PyTorch:
# uv pip install --python .venv/bin/python "torch==2.5.1" \
#   --index-url https://download.pytorch.org/whl/cu121

uv pip install --python .venv/bin/python \
  "ultralytics==8.3.40" "opencv-python-headless==4.10.0.84"
```

For a different CUDA runtime, choose the matching PyTorch wheel index from the
[official PyTorch install selector](https://pytorch.org/get-started/locally/)
and use a compatible, pinned PyTorch version. Do not install GUI OpenCV into
the headless worker environment. These optional packages are not installed by
the normal CPU unit-test suite.

## Local video CLI

From the repository root, run
`PYTHONPATH=worker/src .venv/bin/python -m footballvision_cv --help` for all
options. A typical run:

```sh
PYTHONPATH=worker/src .venv/bin/python -m footballvision_cv match.mp4 \
  --weights yolo11n.pt \
  --device auto \
  --image-size 1280 \
  --confidence-threshold 0.25 \
  --class-confidence ball=0.1 \
  --annotated-output output/annotated.mp4 \
  --results-jsonl output/detections.jsonl
```

The CLI streams one versioned JSONL header, one record per frame, and a final
metrics summary. It does not retain frame results in memory. An absent summary
record means processing did not complete successfully. Video decode,
detection, tracking, encoding, and output errors fail with a non-zero exit
status and a contextual message.

Set `device="cpu"` or `device="cuda"` to select execution explicitly.
`device="auto"` selects CUDA when PyTorch reports that it is available and
otherwise uses CPU. The model weights, configured version, thresholds, input
size, class mapping and selected device are included in output provenance.

Pretrained COCO models label humans as `person`; they cannot reliably tell
players from referees, goalkeepers or spectators. Configuring `class_map` only
maps model class IDs and cannot create distinctions absent from its labels.
Reliable role classification requires a football-specific model, suitable
annotations and evaluation; this stage does not claim that capability.

`IoUTracker` is the educational baseline: it greedily matches only within
object classes, predicts centers from recent motion, and retains tracks for
`max_age` missed frames. Its `Tracker` protocol allows another implementation
to be injected without changing video processing; ByteTrack or BoT-SORT can be
added behind that interface later. The baseline does not perform
appearance-based re-identification or global camera-motion compensation.
Abrupt pans, long occlusions and crowded crossings can still cause identity
switches.

The optional `ConfidenceTracker` applies a two-pass association using the
existing IoU and center-motion gates. Detections above the high threshold can
start tracks. Detections between the low and high thresholds can continue an
unmatched track, but cannot create a new identity. Select it with
`--tracker confidence --tracker-high-confidence 0.5
--tracker-low-confidence 0.1 --max-center-distance 90`. It has no appearance
model or Kalman filter and should be evaluated against labeled footage before
replacing the IoU default.

`TeamColorClassifier` provides a separate match-level baseline. Call
`observe(frame, tracked_detections)` during a pass, then `calibrate()` to group
player tracks into `team_a` and `team_b` from normalized torso color. Referee
and untracked detections are excluded. Call `correct(track_id, team_id)` to
override an observed track. Low-confidence color assignments are omitted.
Color grouping is sensitive to lighting, shadows and occlusion, so assignments
need review and should not be treated as team ground truth.

## Manual ground-truth workflow

Run the frontend with `npm --prefix frontend run dev`, select the existing PNGs
from `.data/experiments/annotation-30/`, draw boxes, and export the labels JSON.
The browser works with the selected local images and does not send them to a
server. Assign an optional consistent track ID only when identity is clear.

Compare the exported file to one of the saved prediction JSONL files with:

```powershell
.venv\Scripts\python.exe ml/scripts/evaluate_ground_truth.py `
  .data\experiments\annotation-30\footballvision-ground-truth.v1.json `
  .data\experiments\crop-1280\tracking.jsonl `
  --output .data\experiments\crop-1280\ground-truth-evaluation.json
```

The evaluator validates the annotation schema and box boundaries, then reports
per-class precision, recall and F1 at IoU 0.50 by default. It counts predicted
track ID switches only on manually labeled player observations. Results cover
the labeled frames and are not estimates for the entire match. Use the same
annotation set to compare full-frame, crop and tiled runs.

`analyze_video` writes an annotated MP4 and returns a versioned
`DetectionArtifact`. Use `results_json_path` for a single JSON artifact that
retains all frames, or `results_jsonl_path` with `retain_frames=False` for
incremental, bounded-memory output. Runtime inference requires Ultralytics
and PyTorch. Video input and annotated output additionally require OpenCV.
They are loaded lazily so mock-based CPU tests do not download weights or
require GPU/CV libraries.

## Optional spatial inference

Omitting `--mode` keeps full-frame behavior. To crop, append
`--mode crop --region LEFT TOP RIGHT BOTTOM` to the video command. Coordinates
are integer source pixels with exclusive right and bottom edges. A nonempty
region must fit every frame. Full mode rejects a region. Review the entire
camera movement and allow margins for players and airborne balls. Objects
outside the region cannot be detected.

For example, on a 1918 by 946 video with a suitable region, append:

```sh
--mode tiled --region 0 272 1918 946 --tile-width 768 --tile-height 384 \
  --overlap 0.25 --image-size 960 --nms-iou 0.5
```

The example uses the default tile dimensions, overlap and cross-tile IoU
threshold. The overlap fraction applies to both axes and must be in [0,1).
Tiles shrink for a smaller region. Their starts are evenly distributed to
cover the edges, so actual overlap depends on the region and pixel rounding.
The grid allows one percentage point of slack to avoid nearly repeated edge
tiles. Each batch contains up to six views.

Ultralytics returns boxes in each view's native pixel coordinates. We clip
them to the view, add its source origin, then suppress lower-confidence
same-class boxes from other tiles above the IoU threshold. The tracker sees
one merged result per frame. The annotated MP4 remains full size. Regional
results include the settings under `provenance.inference` in JSON and JSONL.
