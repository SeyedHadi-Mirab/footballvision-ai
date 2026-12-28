# Software architecture

## Style

FootballVision AI uses a modular monolith for the API and domain services, with
an isolated Python worker runtime for compute-intensive pipelines. The modules
are organized to permit later extraction into separate services.

## Logical components

```text
React dashboard
  -> FastAPI REST API
       -> Match and analysis-run services
            -> SQLite metadata and durable job rows
            -> Local filesystem uploads and run artifacts
       <- worker polls and claims durable jobs
            -> YOLO detection
            -> tracking
            -> team-color grouping
            -> annotated MPEG-4 intermediate
            -> H.264/yuv420p MP4 encoding
            -> browser video and JSONL/JSON artifacts
```

Version 1 uses the local adapters above. PostgreSQL, object storage, and a
broker-backed queue remain production migration options; they are not required
for local use. The API and worker must share the same database and filesystem
roots. A single worker process is supported for this local version.

## Backend modules

- `api`: schemas, authentication boundaries, routes and request validation.
- `matches`: match metadata, video lifecycle and artifact links.
- `datasets`: dataset versions, annotations and exports.
- `training`: training job configuration, runs and evaluation.
- `models`: model versions, registry and promotion.
- `jobs`: queue contracts, state transitions and retry policy.
- `analysis`: detection, tracking, calibration and tactical output contracts.
- `infrastructure`: SQLite, local filesystem storage and durable queue adapters.

## Pipeline stages

1. Video validation and metadata extraction.
2. Frame extraction and optional preprocessing.
3. YOLO detection.
4. Multi-object tracking.
5. Team and referee classification.
6. Camera calibration and homography.
7. Pitch projection and trajectory construction.
8. Metrics and heatmap generation.
9. Artifact publication and analysis completion.

The Version 1 worker runs validation, decode, YOLO detection, tracking,
match-level team-color grouping, and artifact publication. Camera calibration,
pitch projection, and tactical metrics are not implemented yet. Raw detector
frames and tracked frames are published separately so association loss can be
measured independently from detector output.

## Job model

- Jobs have immutable configuration and runtime parameters.
- Jobs move through queued, running, succeeded, failed and cancelled states.
- Stage failures include a machine-readable code and retryable classification.
- SQLite job rows are the durable queue; workers atomically claim queued rows.
- Frame progress is checkpointed against decoded frames.
- Workers checkpoint work rather than holding API state or blocking requests.
- Cancellation is cooperative and does not remove immutable input artifacts.
- A worker restart requeues running jobs whose heartbeat is more than five
  minutes old. Keep one worker active for the local queue.

## Data model

Initial entities:

- `User` or external identity principal.
- `Match`: source video and match metadata.
- `Dataset`: versioned annotation collection.
- `DatasetVersion`: immutable image and annotation snapshot.
- `ModelVersion`: immutable training run and model artifact.
- `AnalysisRun`: match, model, configuration and status.
- `Track`: stable identity with frame observations.
- `Calibration`: pitch points and homography parameters.
- `Artifact`: type, location, checksum and parent run.

## Storage

- SQLite stores persistent match records, immutable run configuration, job
  state, frame progress, errors and relative artifact paths.
- The local filesystem stores uploaded source video and output artifacts.
- SQLite's WAL mode supports concurrent API reads while the worker checkpoints.
- The API validates artifact paths remain inside the configured analysis root.
- Retention and deletion controls are not yet provided.

## API conventions

- REST resources under `/api/v1`.
- `GET /health` is an unversioned process liveness check; it does not assert
  dependency readiness.
- Pydantic models for request and response validation.
- Idempotent job creation using a client or server-generated run ID.
- Polling endpoints for match runs and job progress.
- Stable local endpoints serve the source video, annotated MP4, raw detections,
  tracking JSONL, team assignments and run summary.
- The worker uses the pinned `imageio-ffmpeg` executable to encode browser
  output after inference. Existing MPEG-4 Part 2 artifacts can be converted
  into a `.browser.mp4` sidecar and the API prefers that sidecar without
  changing the saved source result.

## Frontend architecture

- The React dashboard uses the API for uploads, job creation, polling,
  cancellation, retry and persisted artifacts.
- The existing ground-truth annotation workspace is a separate dashboard page.
- Track trajectories and the stable-camera occupancy view use original camera
  pixel coordinates. They are not projected onto a calibrated pitch.

## Security and privacy

- Validate MIME type, container metadata and file size.
- Scan or quarantine uploads before processing if malware controls are deployed.
- Default to private match and model artifacts.
- Avoid embedding model artifacts or signed storage URLs in long-lived UI state.
- Define retention and deletion behavior before production upload support.
- The Version 1 service is a local single-user development application without
  authentication, quotas, antivirus scanning, or remote storage.

## Observability

- Correlated `run_id`, `job_id`, `stage` and `frame_range` identifiers.
- Structured logs and stage timing metrics.
- GPU memory, throughput, inference latency and queue-depth metrics.
- Explicit artifact checksums and model/dataset version references.
