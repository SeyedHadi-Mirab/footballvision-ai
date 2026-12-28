# Repository structure

```text
footballvision-ai/
├── README.md
├── .github/
│   ├── agents/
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
│       ├── unit/
│       ├── integration/
│       └── fixtures/
├── worker/
│   ├── src/
│   ├── tests/
│   └── Dockerfile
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
│   ├── docker/
│   └── compose/
├── scripts/
├── Makefile
└── pyproject.toml
```

Only public, non-sensitive schemas and examples belong in source control.
Uploads, datasets, model weights and generated artifacts are external data and
must be excluded by ignore rules.
