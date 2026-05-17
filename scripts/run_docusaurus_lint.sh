#!/bin/bash
# Run Docusaurus-specific lint checks in Docker (separate from main lint suite).
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

COMPOSE_FILE="docker-compose.ray.yml"
PROFILE="standalone"

echo "[INFO] Rebuilding full Docker stack (mandatory)"
docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" build

echo "[INFO] Running Docusaurus lint tests in container"
docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm \
  -v "$PROJECT_DIR":/home/ray/app \
  -w /home/ray/app \
  griddly-ray-worker \
  pytest tests/docusaurus_lint -v
