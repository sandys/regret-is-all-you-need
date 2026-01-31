#!/bin/bash
# Train SWE-bench with Tinker RL using multi-emulator isolation
#
# This script:
# 1. Builds the Docker stack
# 2. Starts ray-head and 2 Android emulators
# 3. Runs the training script inside ray-worker-tinker
#
# Usage:
#   ./scripts/train_swebench_tinker.sh [args...]
#
# Examples:
#   ./scripts/train_swebench_tinker.sh --dataset verified --limit 5 --num-steps 10
#   ./scripts/train_swebench_tinker.sh --task django__django-10914 --policy stub

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

# Default arguments
NUM_EMULATORS=2
EXTRA_ARGS=()

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --num-emulators)
            NUM_EMULATORS="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

log_info "Training SWE-bench with Tinker GRPO (${NUM_EMULATORS} emulators)"
log_info "Args: ${EXTRA_ARGS[*]:-}"

# Build Docker stack
log_info "Building Docker stack..."
docker compose -f docker-compose.ray.yml --profile standalone build

# Stop any existing containers
log_info "Stopping existing containers..."
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans 2>/dev/null || true

# Start ray-head
log_info "Starting ray-head..."
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head

# Wait for ray-head to be healthy
log_info "Waiting for ray-head to be healthy..."
for i in {1..30}; do
    if docker compose -f docker-compose.ray.yml --profile standalone exec -T ray-head ray status >/dev/null 2>&1; then
        log_info "ray-head is ready"
        break
    fi
    if [[ $i -eq 30 ]]; then
        log_error "ray-head failed to start"
        exit 1
    fi
    sleep 2
done

# Start android emulators
log_info "Starting ${NUM_EMULATORS} Android emulators..."
docker compose -f docker-compose.ray.yml --profile standalone up -d android-world

if [[ $NUM_EMULATORS -ge 2 ]]; then
    docker compose -f docker-compose.ray.yml --profile standalone --profile multi-emulator up -d android-world-1
fi

# Wait for emulators to be healthy
log_info "Waiting for emulators to be healthy (this may take a few minutes)..."
for i in {1..60}; do
    HEALTHY_COUNT=0

    if curl -s --max-time 2 http://localhost:9224/json/version >/dev/null 2>&1; then
        ((HEALTHY_COUNT++))
    fi

    if [[ $NUM_EMULATORS -ge 2 ]]; then
        if curl -s --max-time 2 http://localhost:9225/json/version >/dev/null 2>&1; then
            ((HEALTHY_COUNT++))
        fi
    fi

    if [[ $HEALTHY_COUNT -ge $NUM_EMULATORS ]]; then
        log_info "All ${NUM_EMULATORS} emulators are healthy"
        break
    fi

    if [[ $i -eq 60 ]]; then
        log_error "Emulators failed to start (only ${HEALTHY_COUNT}/${NUM_EMULATORS} healthy)"
        exit 1
    fi

    echo -n "."
    sleep 5
done

# Build CDP URLs
CDP_URLS="ws://android-world:9224"
if [[ $NUM_EMULATORS -ge 2 ]]; then
    CDP_URLS="$CDP_URLS ws://android-world-1:9224"
fi

# Run training
log_info "Starting training..."
docker compose -f docker-compose.ray.yml --profile standalone run \
    --rm \
    -e RAY_ADDRESS=ray-head:6379 \
    ray-worker-tinker \
    python scripts/train_swebench_tinker.py \
        --num-emulators "$NUM_EMULATORS" \
        --cdp-urls $CDP_URLS \
        "${EXTRA_ARGS[@]}"

log_info "Training complete"

# Cleanup (optional - comment out to keep containers running)
# log_info "Stopping containers..."
# docker compose -f docker-compose.ray.yml --profile standalone down
