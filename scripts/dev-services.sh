#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/.env.local"
COMPOSE_FILE="${ROOT_DIR}/deploy/compose/dev-services.yml"

usage() {
  echo "Usage: $0 {up|down}" >&2
  exit 2
}

make_local_env() {
  if [[ -L "${ENV_FILE}" ]]; then
    echo ".env.local must not be a symbolic link." >&2
    exit 1
  fi

  if [[ ! -f "${ENV_FILE}" ]]; then
    command -v openssl >/dev/null 2>&1 || {
      echo "openssl is required to generate local service credentials." >&2
      exit 1
    }

    umask 077
    local temporary_env
    local postgres_user postgres_password minio_user minio_password
    postgres_user="footballvision_$(openssl rand -hex 6)"
    postgres_password="$(openssl rand -hex 32)"
    minio_user="footballvision_$(openssl rand -hex 6)"
    minio_password="$(openssl rand -hex 32)"
    temporary_env="$(mktemp "${ROOT_DIR}/.env.local.XXXXXX")"
    {
      printf 'POSTGRES_USER=%s\n' "${postgres_user}"
      printf 'POSTGRES_PASSWORD=%s\n' "${postgres_password}"
      printf 'MINIO_ROOT_USER=%s\n' "${minio_user}"
      printf 'MINIO_ROOT_PASSWORD=%s\n' "${minio_password}"
    } >"${temporary_env}"
    chmod 600 "${temporary_env}"
    mv "${temporary_env}" "${ENV_FILE}"
    echo "Created ${ENV_FILE} with permissions restricted to the current user."
  else
    chmod 600 "${ENV_FILE}"
  fi
}

case "${1:-}" in
  up)
    make_local_env
    mkdir -p "${ROOT_DIR}/.data/postgres" "${ROOT_DIR}/.data/minio"
    docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" up -d
    ;;
  down)
    if [[ ! -f "${ENV_FILE}" ]]; then
      echo "No .env.local exists; local services have not been initialized."
      exit 0
    fi
    chmod 600 "${ENV_FILE}"
    docker compose --env-file "${ENV_FILE}" -f "${COMPOSE_FILE}" down
    ;;
  *)
    usage
    ;;
esac
