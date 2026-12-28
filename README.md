# FootballVision AI

FootballVision AI is a modular web application for analysing football match
video captured from a single camera. Version 1 accepts local match video,
detects and tracks players, referees and the ball, and provides camera-coordinate
review. Pitch calibration and tactical statistics remain future work.

The Version 1 branch contains a local video analysis application: a FastAPI API,
a durable SQLite job queue, a separate CUDA worker, and a React dashboard. Its
current CV outputs include detections, experimental track IDs and unsupervised
team-color groups. Read the quality notes below before treating those outputs
as verified match statistics.

## Documentation

- [Requirements](docs/requirements.md)
- [Architecture](docs/architecture.md)
- [Repository structure](docs/repository-structure.md)
- [Development roadmap](docs/roadmap.md)
- [Agent workflow](docs/agent-workflow.md)
- [Agent module ownership](docs/agent-ownership.md)
- [Architecture decision records](docs/decisions/)
- [Local development and startup](docs/local-development.md)
- [Version 1 plan and verification](docs/version-1-plan.md)

## Local Version 1 startup

Use the repository's existing `.venv` and the existing CUDA-enabled PyTorch,
Ultralytics, and OpenCV installation. The setup does not install GPU packages.
On Windows, open three PowerShell terminals and follow the local startup guide
to run the API, worker, and dashboard. The development UI is available at
`http://127.0.0.1:5173/`.

Local uploads, SQLite metadata, and run artifacts are stored below `.data/`.
The API and worker use the same local database and filesystem roots; keep them
on the same computer. Full-frame, crop, and tiled inference are selectable.
The crop reference region is specific to the prepared match clip.

## Planning principles

- Keep API, domain, ML, storage and interface concerns separate.
- Make long-running ML work asynchronous and observable.
- Prefer explicit versioned artifacts for datasets, models and analysis runs.
- Support CPU development while preserving first-class CUDA execution.
- Ship testable vertical slices instead of implementing the entire pipeline at once.

## Current quality limits

- The two-pass confidence tracker dropped 7,718 person detections in the
  recorded comparison because unmatched detections below its high-confidence
  start threshold do not create tracks. Raw detections and tracker assignments
  are now stored as separate artifacts.
- Team-color assignments are unsupervised and match-relative. They have not
  been scored against labels.
- The 30 prepared annotation frames are available, but manual ground-truth
  labels have not yet been entered. Detection counts are not accuracy scores.
- Trajectories and occupancy are in camera pixels. The occupancy view is shown
  only when the user marks the camera stable; it is not a calibrated pitch map.
