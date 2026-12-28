# Software architecture

## Style

FootballVision AI uses a modular monolith for the API and domain services, with
an isolated Python worker runtime for compute-intensive pipelines. The modules
are organized to permit later extraction into separate services.

## Logical components

```text
React dashboard
  -> FastAPI HTTP/WebSocket API
       -> Application services
            -> PostgreSQL metadata
            -> Object storage
            -> Job queue
       -> ML worker runtime
            -> Dataset registry
            -> Model registry
            -> Detection/tracking/calibration/analytics stages
```

## Backend modules

- `api`: schemas, authentication boundaries, routes and request validation.
- `matches`: match metadata, video lifecycle and artifact links.
- `datasets`: dataset versions, annotations and exports.
- `training`: training job configuration, runs and evaluation.
- `models`: model versions, registry and promotion.
- `jobs`: queue contracts, state transitions and retry policy.
- `analysis`: detection, tracking, calibration and tactical output contracts.
- `infrastructure`: database, object storage, queue and messaging adapters.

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

Each stage has an explicit input/output contract and emits structured progress
and metrics. Stages must be usable independently for tests and local debugging.

## Job model

- Jobs have immutable configuration and runtime parameters.
- Jobs move through queued, running, succeeded, failed and cancelled states.
- Stage failures include a machine-readable code and retryable classification.
- Workers acknowledge and checkpoint work rather than holding API state.
- Cancellation is cooperative and does not remove immutable input artifacts.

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

- PostgreSQL stores relational metadata and job state.
- Object storage stores videos, datasets, model weights and derived artifacts.
- Local filesystem storage is the development adapter.
- Redis is an optional queue/cache adapter, not a source of durable truth.

## API conventions

- REST resources under `/api/v1`.
- `GET /health` is an unversioned process liveness check; it does not assert
  dependency readiness.
- Pydantic models for request and response validation.
- Idempotent job creation using a client or server-generated run ID.
- Polling endpoints for MVP status; WebSockets or Server-Sent Events are an incremental enhancement.
- Paginated list endpoints and stable artifact URLs.

## Frontend architecture

- Route-based feature slices for matches, datasets, models and dashboard views.
- Shared API client and typed domain models.
- Components are separated from transport and ML-specific logic.
- Heavy visualisations are isolated components with unit and interaction tests.

## Security and privacy

- Validate MIME type, container metadata and file size.
- Scan or quarantine uploads before processing if malware controls are deployed.
- Default to private match and model artifacts.
- Avoid embedding model artifacts or signed storage URLs in long-lived UI state.
- Define retention and deletion behavior before production upload support.

## Observability

- Correlated `run_id`, `job_id`, `stage` and `frame_range` identifiers.
- Structured logs and stage timing metrics.
- GPU memory, throughput, inference latency and queue-depth metrics.
- Explicit artifact checksums and model/dataset version references.
