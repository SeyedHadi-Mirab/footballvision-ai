.PHONY: format-check lint typecheck test ci services-up services-down \
	frontend-format-check frontend-lint frontend-typecheck frontend-test frontend-build

format-check:
	uv run ruff format --check .
	@if [ -f frontend/package.json ]; then $(MAKE) frontend-format-check; else echo "Skipping frontend format check (frontend/package.json not present)."; fi

lint:
	uv run ruff check .
	@if [ -f frontend/package.json ]; then $(MAKE) frontend-lint; else echo "Skipping frontend lint (frontend/package.json not present)."; fi

typecheck:
	@set --; \
	if [ -d backend/src ]; then set -- "$$@" backend/src; fi; \
	if [ -d worker/src ]; then set -- "$$@" worker/src; fi; \
	if [ "$$#" -gt 0 ]; then uv run mypy "$$@"; else echo "Skipping mypy (Python source directories are not present)."; fi
	@if [ -f frontend/package.json ]; then $(MAKE) frontend-typecheck; else echo "Skipping frontend typecheck (frontend/package.json not present)."; fi

test:
	uv run pytest
	@if [ -f frontend/package.json ]; then $(MAKE) frontend-test; else echo "Skipping frontend tests (frontend/package.json not present)."; fi

ci: format-check lint typecheck test
	@if [ -f frontend/package.json ]; then $(MAKE) frontend-build; else echo "Skipping frontend build (frontend/package.json not present)."; fi

services-up:
	./scripts/dev-services.sh up

services-down:
	./scripts/dev-services.sh down

frontend-format-check:
	npm --prefix frontend run format:check

frontend-lint:
	npm --prefix frontend run lint

frontend-typecheck:
	npm --prefix frontend run typecheck

frontend-test:
	npm --prefix frontend run test

frontend-build:
	npm --prefix frontend run build
