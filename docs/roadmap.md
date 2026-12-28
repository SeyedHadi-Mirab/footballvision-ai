# Incremental development roadmap

## Phase 0: Foundation

1. Create backend, worker and frontend project scaffolding.
2. Configure formatting, linting, type checking and test runners.
3. Add local PostgreSQL and object-storage development adapters.
4. Add Docker Compose development services.
5. Add CI for backend, worker and frontend changes.

**Exit:** all three applications start, health checks pass and CI is green.

## Phase 1: Match ingestion and jobs

1. Implement match upload metadata and artifact storage.
2. Implement job creation, state transitions and status polling.
3. Add a local worker and retry/cancel behavior.
4. Add the matches dashboard view.

**Exit:** a video can be uploaded and tracked through a recoverable local job.

## Phase 2: Detection and tracking vertical slice

1. Add a detector contract and a small CPU-compatible test model.
2. Integrate YOLO inference behind the contract.
3. Implement multi-object tracking.
4. Add frame overlays and track export artifacts.
5. Add GPU/CPU benchmark reporting.

**Exit:** a short fixture video produces persisted detections and stable tracks.

## Phase 3: Team classification

1. Implement team feature extraction.
2. Calibrate team assignments from match context.
3. Support manual correction.
4. Add referee and goalkeeper-aware boundaries where supported.

**Exit:** tracks can be displayed in a consistent team color with correction data.

## Phase 4: Pitch calibration and mapping

1. Implement calibration data entry and homography estimation.
2. Validate projected points and calibration quality.
3. Generate trajectories and heatmaps.
4. Add pitch visualisation views.

**Exit:** an annotated frame can be projected to a 2D pitch and inspected.

## Phase 5: Dataset and model workflow

1. Implement dataset versions and annotation import/export.
2. Add annotation correction tools.
3. Implement YOLO training and evaluation jobs.
4. Implement model registry and run selection.

**Exit:** a dataset and training run can produce a selectable model version.

## Phase 6: Tactical metrics and hardening

1. Add possession, distance, speed and zone statistics.
2. Improve progress, cancellation and artifact cleanup.
3. Add end-to-end fixtures and performance tests.
4. Document CUDA deployment and operational troubleshooting.

**Exit:** an end-to-end demo works locally and critical states are recoverable.
