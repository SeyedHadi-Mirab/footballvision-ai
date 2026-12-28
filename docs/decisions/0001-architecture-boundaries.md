# ADR-001: Modular monolith and isolated ML worker

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

FootballVision AI needs FastAPI APIs, asynchronous GPU work and a React dashboard.
The team size and deployment complexity are initially small, while ML stages
require isolated dependencies and independent scaling.

## Decision

Use a modular monolith for product and API services. Run ML stages in a separate
worker process communicating through a queue contract. Keep stage interfaces
framework-independent so modules can later become services.

## Consequences

- Local development requires coordinating the API and worker.
- Durable metadata and object-storage paths prevent workers from sharing memory.
- GPU and CPU dependencies can evolve without destabilizing the API image.
- Module extraction is possible but can remain deferred.
