# Specialized agent workflow

Use narrow, reviewable tasks and explicit acceptance criteria. Separate product,
architecture, implementation and verification responsibilities.

## Recommended roles

| Role | Scope |
| --- | --- |
| Architect | module boundaries, contracts, data model and decision records |
| Backend | FastAPI, persistence, job APIs and orchestration |
| Computer vision | detection, tracking, calibration and visualisation artifacts |
| Training | datasets, YOLO training, evaluation and model registry |
| Frontend | React views, API integration and interactive visualisations |
| Test | unit/integration fixtures and end-to-end scenarios |
| Reviewer | correctness, regressions and maintainability |
| Security | upload, artifact and dependency review |

## Task handoff format

Each implementation task should specify:

- exact files or modules in scope
- requirements and acceptance criteria
- dependencies and interfaces
- test commands or fixture expectations
- constraints on scope and generated artifacts
- whether GPU or external infrastructure is required

## Required review gates

- API changes include schema and migration review.
- Worker changes include stage contract and idempotency tests.
- ML changes include fixture metrics and artifact lineage.
- Frontend changes include accessibility and responsive behavior checks.
- Dependency changes include license and advisory review.
- Secrets and generated data must not enter source control.
