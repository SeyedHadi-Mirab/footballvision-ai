# Agent module ownership and dependencies

Agent profiles live in `.github/agents/`; shared rules live in
`.github/copilot-instructions.md`. Ownership is organized by file path so
agents can implement independent work in parallel.

## Write ownership

| Agent | Primary write scope | Explicitly out of scope |
| --- | --- | --- |
| Architect | `docs/architecture.md`, `docs/decisions/**`, this ownership map, `contracts/**` | Product implementation and generated code |
| Computer Vision | `worker/src/footballvision_cv/**`, `worker/tests/vision/**` | Worker startup/orchestration, API, training pipeline |
| ML Research | `ml/**` | API, inference worker, committed datasets or model weights |
| Backend | `backend/**`, `worker/src/footballvision_worker/**`, `worker/tests/worker/**` | CV algorithms, React UI, training experiments |
| Frontend | `frontend/**` | Backend schemas and ML implementation |
| QA | `.github/workflows/**`, top-level `tests/**`, shared root-level test/CI configuration | Feature implementation; feature owners add their focused module tests |

If a needed directory does not exist yet, create it only within the assigned
scope. Avoid modifying another agent's owned paths; request a contract change
or split the work into coordinated changes when crossing boundaries.

## Dependency direction

```text
Frontend ──HTTP/typed API──> Backend ──job/artifact contracts──> Worker
                                                               ├──> Computer Vision stages
                                                               └──> ML model artifacts
ML Research ──versioned model/data contracts───────────────────┘
Architect ──owns shared contracts and architecture decisions──> all modules
QA ──validates each module and cross-module integration; does not own feature code
```

- `contracts/**` contains stable, versioned schemas shared across processes;
  it must not import implementation modules.
- Backend owns the public FastAPI/OpenAPI surface. Frontend consumes it and
  must not redefine server behavior.
- Backend owns job lifecycle and worker orchestration. Worker stages receive
  explicit inputs and publish versioned artifacts through contracts.
- Computer Vision owns detector/tracker/calibration algorithms and their
  focused tests. It does not own queueing, persistence or training.
- ML Research owns dataset preparation, training, evaluation and model
  packaging. It publishes versioned artifacts consumed by the worker.
- QA owns cross-cutting CI and integration harnesses. Feature agents own unit
  tests beside their code; coordinate shared fixture changes with QA.
- No module reads another module's internal database tables or imports its
  private implementation package. Cross-boundary communication uses contracts.

## Parallel handoff

Before parallel work, agree on the relevant contract, file ownership and
acceptance criteria. An interface-changing task should land or be agreed first;
consumers may then implement against that stable contract independently. Keep
pull requests narrow and avoid broad formatting or generated-file churn.
