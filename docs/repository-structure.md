# Repository structure

```text
footballvision-ai/
├── README.md
├── .github/
│   ├── agents/
│   ├── workflows/
│   └── copilot-instructions.md
├── contracts/
│   └── versioned cross-process schemas
├── docs/
│   ├── requirements.md
│   ├── architecture.md
│   ├── repository-structure.md
│   ├── roadmap.md
│   ├── agent-workflow.md
│   ├── agent-ownership.md
│   └── decisions/
├── backend/
│   ├── src/
│   │   └── footballvision/
│   │       ├── api/
│   │       ├── application/
│   │       ├── domain/
│   │       ├── infrastructure/
│   │       ├── analysis/
│   │       ├── datasets/
│   │       ├── models/
│   │       ├── jobs/
│   │       └── matches/
│   └── tests/
│       ├── api/
│       ├── unit/
│       ├── integration/
│       └── fixtures/
├── worker/
│   ├── src/
│   │   └── footballvision_worker/
│   └── tests/
├── frontend/
│   ├── src/
│   ├── public/
│   └── tests/
├── ml/
│   ├── configs/
│   ├── datasets/
│   ├── experiments/
│   ├── scripts/
│   └── tests/
├── deploy/
│   └── compose/
├── scripts/
├── Makefile
├── pyproject.toml
└── uv.lock
```

Only public, non-sensitive schemas and examples belong in source control.
Uploads, datasets, model weights and generated artifacts are external data and
must be excluded by ignore rules.
