# FootballVision AI shared instructions

These instructions apply to all contributors and Copilot agents. Follow the
module ownership map in `docs/agent-ownership.md`; the selected agent profile
adds its role-specific scope.

## Engineering standards

- Implement only the requested slice; do not build the entire product at once.
- Keep modules cohesive and depend on explicit interfaces, not another
  module's private internals.
- Preserve type safety. Validate API inputs and return explicit, useful errors.
- Keep changes small, readable and consistent with existing patterns.
- Add focused tests for behavior changed or introduced. Do not weaken tests to
  make a change pass.
- Run the narrowest relevant formatter, linter, type checker and tests; report
  commands that were unavailable or failed.
- Do not add a dependency without a clear need. Check its maintenance, license
  and security advisories before adoption.
- Keep Python dependencies in `pyproject.toml` and `uv.lock`. Use
  `uv sync --python .venv\Scripts\python.exe` from this repository root; the
  default groups include the CUDA worker stack. Do not use ad hoc `uv pip`
  installs or sync a different project's environment.
- Keep documentation, schemas and tests aligned with behavior.

## Architecture conventions

- Use the modular-monolith API plus isolated worker architecture in
  `docs/architecture.md`.
- Keep API request handling responsive; CPU/GPU-heavy video work runs as
  asynchronous jobs.
- Treat job configuration, model versions and published artifacts as explicit
  inputs/outputs. Preserve run, dataset and model lineage.
- Use versioned cross-process contracts; do not share in-memory objects between
  API and worker processes.
- Make pipeline stages independently testable, observable and replaceable.
- Support CPU development and CUDA-enabled local NVIDIA execution without
  assuming a GPU is available in tests.
- Keep original inputs immutable; keep generated videos, datasets, model
  weights, checkpoints and experiments out of Git.
- Follow dependency direction and path ownership in
  `docs/agent-ownership.md`. Coordinate before editing shared contracts.

## Security and privacy

- Never commit credentials, access tokens, private keys, `.env` files or
  sensitive match footage, annotations or model artifacts.
- Treat uploaded video, archives, metadata, filenames and annotations as
  untrusted input. Validate type, size, duration and structure before parsing.
- Prevent path traversal and unsafe archive extraction; write only to
  application-controlled storage locations.
- Do not execute uploaded content, dataset-provided code or model hooks.
- Keep match and model artifacts private by default. Authorize every read,
  update and delete; do not expose long-lived storage credentials or URLs.
- Avoid logging raw video, personal data, credentials or full signed URLs.
- Surface failures explicitly; do not hide errors behind broad exception
  handlers or success-shaped fallback values.
- Do not disable security controls or tests to bypass a failing check.
