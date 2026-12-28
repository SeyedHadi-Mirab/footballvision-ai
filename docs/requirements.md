# Requirements

## Product goal

Enable a user to upload one match video recorded by a single camera and obtain
player, team, ball and tactical analysis on an interactive React dashboard.

## Functional requirements

### FR-1 Match management

- Upload an MP4 or supported video file with metadata.
- Display upload, validation, processing and failure states.
- Store the original video and derived artifacts.
- Allow users to list, open and delete match analyses.

### FR-2 Object detection

- Run YOLO-based detection for players, referees and the ball.
- Produce per-frame bounding boxes and confidence scores.
- Support configurable model, image size, confidence threshold and device.
- Preserve detection outputs for replay and evaluation.

### FR-3 Multi-object tracking

- Assign stable track identifiers across frames.
- Correctly associate detections to tracks without conflating players.
- Record track history, misses and re-identification events.
- Export tracking metrics and processed-frame overlays.

### FR-4 Team classification

- Classify player detections into teams.
- Use visual features and match-level context rather than order alone.
- Allow manual correction of uncertain or incorrect assignments.
- Represent referees separately from team classes.

### FR-5 Pitch mapping

- Calibrate the camera for a match using pitch landmarks or a homography workflow.
- Transform image coordinates into normalized 2D pitch coordinates.
- Detect invalid or low-confidence calibration states.
- Surface calibration quality and allow recalibration.

### FR-6 Analysis

- Generate player trajectories and movement paths.
- Generate team and individual heatmaps.
- Calculate possession, distance, speed, density and in-pitch zone metrics.
- Clearly distinguish estimated metrics from ground-truth measurements.
- Include match time and frame rate in all temporal analysis.

### FR-7 Annotation and training

- Import and manage custom image datasets and annotations.
- Create, correct and export bounding-box annotations.
- Configure YOLO training and fine-tuning jobs.
- Track dataset/model lineage and hyperparameters.
- Evaluate against held-out data with reproducible metrics.
- Allow model registry selection for new analyses.

### FR-8 Dashboard

- Display upload and job progress.
- Replay the source video with detection overlays.
- Display 2D pitch positions, trajectories and heatmaps.
- Filter by team, track, time range and metric.
- Support calibration review and manual team correction.

## Non-functional requirements

- **NFR-1 Modularity:** pipeline stages are independently testable and replaceable.
- **NFR-2 Async processing:** GPU jobs do not block API request handling.
- **NFR-3 Progress:** the UI receives live job status and meaningful stage progress.
- **NFR-4 Reproducibility:** runs store configuration, code/model versions and inputs.
- **NFR-5 GPU support:** CUDA execution is supported on a local NVIDIA host.
- **NFR-6 Scalability:** storage and job interfaces remain swappable for a queue or object store.
- **NFR-7 Security:** reject oversized or unsupported uploads and protect artifacts.
- **NFR-8 Performance:** every stage reports throughput and frame latency.
- **NFR-9 Data integrity:** retain original inputs and immutable run outputs.
- **NFR-10 Testability:** fixtures cover API, pipeline, geometry and model-contract behavior.

## Assumptions and constraints

- The primary input is a fixed or slowly moving broadcast-style camera.
- Heavy training and inference run on the local host or an explicitly configured worker.
- The MVP focuses on one pitch and match at a time.
- Camera calibration, team assignment and tracking quality may require user review.
- Core implementation uses React, FastAPI and Python ML libraries.
- CUDA is required only for GPU-accelerated execution; CPU execution remains supported.

## Initial acceptance criteria

- A match can be uploaded and a job created through the API.
- A submitted video can progress through detection, tracking and analysis stages.
- A user can inspect status and cancel or retry a recoverable job.
- Detection and tracking outputs can be inspected as frame-level artifacts.
- Pitch projections are tied to an explicit, validated homography.
- Dashboard views read from versioned analysis artifacts, not ad hoc notebook output.
- Core services and workers run through a reproducible local development setup.
