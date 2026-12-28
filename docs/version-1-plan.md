# Version 1 development plan

## Detection reference

Use the saved crop-1280 run as the provisional person-detection reference for
the prepared match clip. Full-frame, crop, and tiled inference remain
selectable. Tiled ball detection remains experimental: raw ball coverage is
not active-ball accuracy. The proposed crop `(0, 272, 1918, 946)` was reviewed
across that clip and must be rechecked before use with another camera or match.

The 30 original annotation frames are already available at
`.data/experiments/annotation-30/`. Reuse them; do not generate a duplicate
annotation set. The files and labels remain outside Git.

## Work package status

1. **Advanced tracking — implemented, not validated for identity accuracy.**
   The two-pass confidence tracker can be selected beside the IoU baseline.
   In the saved crop-1280 comparison, IoU assigned 48,441 person detections and
   the confidence tracker assigned 40,723, a difference of 7,718. Its high
   confidence threshold is 0.50; unmatched detections from 0.25 to 0.50 can
   continue an existing track but cannot start a track. The default player
   detector threshold is 0.25, so unmatched lower-confidence candidates are
   dropped by the association policy. This is not a detector miss count or an
   identity-accuracy result. New runs preserve post-threshold raw detector
   frames in `detections.jsonl` and tracker assignments separately in
   `tracking.jsonl`.
2. **Team classification — integrated, unsupervised.** The worker collects
   upper-body color samples and publishes match-relative assignments. The
   local E2E run calibrated 442 tracks out of 470 observed player IDs. Those
   assignments have not been compared against manual labels.
3. **Ground-truth evaluation — workflow implemented, labels outstanding.**
   The separate annotation workspace reuses the 30 prepared images and exports
   the versioned schema. Per-class detection and player ID-switch evaluation
   is available once manual annotations are entered. No accuracy or improved
   identity claim is made before that work.
4. **Backend and worker — integrated.** SQLite persists matches, job
   configuration, status, frame progress, errors and artifact paths. The
   local worker claims durable jobs in a separate process and writes annotated
   MP4, raw detections, tracked detections, team assignments and a summary.
   The API serves source and result artifacts and supports cancellation and
   retry. One local worker process is supported.
5. **Dashboard — implemented and API-connected.** The match library, upload,
   inference configuration, job progress/actions, original and processed
   playback, team/player filters, camera-coordinate trajectories, stable
   camera occupancy view and run provenance are present. The annotation page
   remains separate. Occupancy is not pitch-calibrated.
6. **End-to-end verification — completed locally.** On 2026-12-28, the
   application uploaded `match_test.mp4` to the local API, completed CUDA
   inference and tracking, saved all five artifacts, served them through the
   API, and retained match/job records across an API restart. A second runtime
   check exercised cancellation after four decoded frames. An intentionally
   malformed MP4 passed container signature validation, then failed in the
   worker with a persisted processing error; retry created attempt 2 and
   reported the same failure. Exact measured results appear below.

## Local end-to-end run

The local run used the existing `.venv`, PyTorch 2.5.1+cu121, Ultralytics
8.3.40, OpenCV 4.10.0, YOLO11n weights from `.data/cv-smoke/yolo11n.pt`,
CUDA device 0, image size 1280, crop mode, global confidence 0.25, ball
confidence 0.10, and the IoU tracker.

| Measure | Result |
| --- | ---: |
| Video | 1918 × 946, 30 FPS, 78.9 seconds |
| Frames processed | 2,367 / 2,367 |
| Worker wall time | 272.37 seconds |
| Processing throughput | 8.69 frames/second |
| Raw detections | 49,716 |
| Tracked detections | 49,716 |
| Unique person IDs | 470 |
| Team assignments | 442 |
| PyTorch peak allocated GPU memory | 151.83 MiB |
| Annotated MP4 | 130,078,961 bytes |

The detector/tracker counts are run outputs, not quality scores. Team-color
assignments are unsupervised, and tracking identity accuracy remains unknown.
The timing includes per-frame progress persistence and team feature extraction.
The SQLite checkpoint path has since been optimized to avoid re-running schema
setup for every operation; the measured wall time above is from the prior
checkpoint implementation and should not be used as the optimized throughput.

## Remaining acceptance work

- Manually label the existing 30 frames and run the detection/identity
  evaluator.
- Review team assignments against those labels; add a correction UI only if
  the annotation review shows it is needed.
- Re-measure end-to-end throughput and memory after the SQLite checkpoint
  optimization. Do not compare identity accuracy without verified ground truth.
- Revalidate the crop region for each new camera, and keep tiled ball results
  experimental until active-ball labels are available.
- Confirm original and annotated video decoding in a normal supported browser.
  API range responses and inline content headers were verified, but the local
  headless browser could not complete its media check because its GPU process
  crashed before page inspection.

## Branch lineage

- `feature/pitch-tiled-inference` contains the completed spatial inference
  implementation and prior comparisons.
- `feature/version-1` carries that work forward with tracking, team
  classification, annotation/evaluation tools, local execution and dashboard
  integration.
