# FootballVision AI Version 1 release notes

Status: local release candidate on `feature/version-1`
Review date: 2026-12-28

## Implemented

- Local match video upload and validation, persistent match and job records,
  restart recovery, frame-based progress, cancellation, retry and failure
  reporting.
- Separate local worker for YOLO inference, tracking and team-color grouping.
  Full-frame, pitch-region crop and overlapping tiled inference are selectable.
- Raw detector JSONL is stored separately from tracking assignments. Team
  assignments and analysis configuration are stored with each run.
- Experimental two-pass confidence tracking alongside the IoU baseline.
- React and TypeScript dashboard with a match library, upload and analysis
  configuration, job controls, source and processed video playback, team and
  player filters, tracking IDs, camera-coordinate trajectories and stable
  camera occupancy visualization.
- Separate manual annotation workspace and ground-truth evaluation workflow.
  The existing 30 original annotation frames are retained for manual labeling.
- Processed video is encoded as H.264/AVC with `yuv420p`. Existing MPEG-4 Part
  2 result files can be converted to browser-ready sidecars without repeating
  inference; original artifacts remain unchanged.
- Reproducible Python dependencies in `pyproject.toml` and `uv.lock`. A normal
  `uv sync --python .venv\Scripts\python.exe` includes the pinned CUDA 12.1
  PyTorch stack by default. CPU inference is supported through the CV CLI or
  API configuration with `device: cpu`; the canonical lock still installs the
  CUDA-enabled wheel.

## Verification

- Python: 86 tests passed. Ruff lint and format checks passed; mypy passed for
  30 source files.
- Frontend: 6 tests passed. ESLint, TypeScript checking and production build
  passed.
- CUDA: PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121 loaded on the NVIDIA
  RTX 4050; Ultralytics 8.3.40 and OpenCV 4.10.0.84 were present. CUDA was
  available and a tensor operation returned `14.0`.
- A local 8-frame smoke video completed through the worker on CUDA. It
  processed all frames, wrote tracking/team/summary artifacts and a 62,370-byte
  H.264/yuv420p MP4, and reported 69.21 MiB peak allocated GPU memory.
- The documented CPU CLI mode also completed the same 8-frame sample, with 21
  detections in 3.31 seconds of measured inference time.
- The processed-video endpoint returned `206 Partial Content` for a byte-range
  request and `200 OK` for the full file. The served bytes matched the local
  artifact hash. FFmpeg decoded all 8 smoke frames.
- Chrome loaded, played and sought both the saved match output and the new
  worker output. The saved match duration was 78.9 seconds; the smoke output
  duration was 1 second. The dashboard showed a selected-player trajectory and
  drew the stable-camera occupancy map.
- `uv sync --dry-run` reported that the repository environment was up to date
  and required no changes.

## Known limitations

- Detection, tracking and team counts are outputs, not ground-truth accuracy
  measurements. No verified identity-accuracy improvement is claimed.
- The 30 prepared frames still need manual labels before detection precision,
  recall and tracking identity metrics can be reported.
- The existing crop-1280 result is a provisional person-detection reference
  for its prepared camera. Recheck the crop before applying it to another
  camera or match.
- Tiled ball detection remains experimental. Raw ball coverage is not active-
  ball detection accuracy.
- The two-pass tracker dropped 7,718 person detections relative to the IoU
  run in the saved experiment. The confidence thresholds and association
  behavior need labeled evaluation.
- Team-color grouping is unsupervised and can misclassify players. Stable-
  camera occupancy is accumulated in camera pixels, not calibrated pitch
  coordinates.
- The dashboard currently defaults analysis jobs to `cuda:0`; CPU inference
  is available through the CLI or API but is not selectable in the dashboard.
- Version 1 is a single-computer local application with one worker process.
  Distributed jobs and remote storage are not included.

## Remaining accuracy validation

1. Manually label the existing 30 frames; do not generate a duplicate set.
2. Run detection evaluation by class and confidence threshold.
3. Evaluate player identity continuity, switches and fragmentation against
   verified ground truth for both trackers.
4. Review team assignments against labeled players and report classification
   errors.
5. Keep tiled ball claims limited to labeled active-ball results.

See [the Version 1 plan](version-1-plan.md) for experimental details and
measured run provenance.
