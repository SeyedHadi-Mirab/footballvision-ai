# FootballVision AI

FootballVision AI is a modular web application for analysing football match video
captured from a single camera. The initial release will accept a match video,
detect and track players, referees and the ball, calibrate the camera view to a
2D pitch, and generate tactical visualisations and statistics.

This repository currently defines the product requirements and implementation
plan. Application code will be added incrementally in the roadmap below.

## Documentation

- [Requirements](docs/requirements.md)
- [Architecture](docs/architecture.md)
- [Repository structure](docs/repository-structure.md)
- [Development roadmap](docs/roadmap.md)
- [Agent workflow](docs/agent-workflow.md)
- [Agent module ownership](docs/agent-ownership.md)
- [Architecture decision records](docs/decisions/)

## Planning principles

- Keep API, domain, ML, storage and interface concerns separate.
- Make long-running ML work asynchronous and observable.
- Prefer explicit versioned artifacts for datasets, models and analysis runs.
- Support CPU development while preserving first-class CUDA execution.
- Ship testable vertical slices instead of implementing the entire pipeline at once.
