#!/usr/bin/env bash
#
# Run Design2Code tasks with Tinker RL training.
#
# Usage:
#   ./scripts/run_design2code_tinker.sh [INSTANCE_ID] [OPTIONS]
#
# Examples:
#   # Run single task with stub policy (for testing)
#   ./scripts/run_design2code_tinker.sh design2code_0000 --policy stub
#
#   # Run with Qwen model
#   ./scripts/run_design2code_tinker.sh design2code_0000 --model Qwen/Qwen2.5-7B-Instruct
#
#   # Run all tasks from directory
#   ./scripts/run_design2code_tinker.sh --task-dir /path/to/tasks --limit 10
#
# CRITICAL: This script runs inside Docker containers. Never run the Python
# script directly on the host machine.
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $*"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $*"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $*" >&2
}

# Parse arguments
INSTANCE_ID=""
EXTRA_ARGS=()
POLICY_IS_STUB=false
HAS_TASK_DIR=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --policy)
            if [[ "${2:-}" == "stub" ]]; then
                POLICY_IS_STUB=true
            fi
            EXTRA_ARGS+=("$1" "$2")
            shift 2
            ;;
        --task-dir)
            HAS_TASK_DIR=true
            EXTRA_ARGS+=("$1")
            if [[ $# -gt 1 && ! "${2:-}" == --* ]]; then
                EXTRA_ARGS+=("$2")
                shift
            fi
            shift
            ;;
        --*)
            EXTRA_ARGS+=("$1")
            if [[ $# -gt 1 && ! "${2:-}" == --* ]]; then
                EXTRA_ARGS+=("$2")
                shift
            fi
            shift
            ;;
        *)
            if [ -z "${INSTANCE_ID}" ]; then
                INSTANCE_ID="$1"
            else
                EXTRA_ARGS+=("$1")
            fi
            shift
            ;;
    esac
done

# Disallow mixing instance-id and task-dir.
if [ "${HAS_TASK_DIR}" = true ] && [ -n "${INSTANCE_ID}" ]; then
    log_error "Cannot combine INSTANCE_ID with --task-dir. Use one or the other."
    exit 1
fi

# Check for Tinker API key (only required for real tinker policy)
if [ "$POLICY_IS_STUB" = false ] && [ -z "${TINKER_API_KEY:-}" ]; then
    log_error "TINKER_API_KEY environment variable is required for --policy tinker"
    echo ""
    echo "Get your API key from Tinker console and export it:"
    echo "  export TINKER_API_KEY='your-api-key'"
    echo ""
    echo "Or pass --policy stub to test without API key."
    exit 1
fi

# If using stub policy without API key, that's OK
if [ "$POLICY_IS_STUB" = true ] && [ -z "${TINKER_API_KEY:-}" ]; then
    export TINKER_API_KEY="stub-key-not-used"
fi

# Default instance ID (only if not using --task-dir)
if [ "${HAS_TASK_DIR}" = false ]; then
    INSTANCE_ID="${INSTANCE_ID:-design2code_0000}"
fi

if [ "${HAS_TASK_DIR}" = true ]; then
    log_info "Running Design2Code with Tinker (task-dir mode)"
else
    log_info "Running Design2Code with Tinker: ${INSTANCE_ID}"
fi
log_info "Extra args: ${EXTRA_ARGS[*]:-none}"

# Detect Docker socket GID for proper permissions
if [ -S /var/run/docker.sock ]; then
    export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
else
    export DOCKER_GID=998
fi

cd "${PROJECT_ROOT}"

# Build the stack (CRITICAL: always rebuild before running)
log_info "Building Docker stack..."
docker compose -f docker-compose.ray.yml --profile standalone build

# Start required services
log_info "Starting Ray head and Android emulator..."
docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-ray-head griddly-android-world

# Wait for Ray head to be ready
log_info "Waiting for Ray head..."
MAX_WAIT=60
WAITED=0
while ! docker compose -f docker-compose.ray.yml exec -T griddly-ray-head ray status >/dev/null 2>&1; do
    sleep 1
    WAITED=$((WAITED + 1))
    if [ $WAITED -ge $MAX_WAIT ]; then
        log_error "Ray head not ready after ${MAX_WAIT}s"
        exit 1
    fi
done
log_info "Ray head ready"

# Wait for CDP to be ready
log_info "Waiting for CDP connection..."
MAX_WAIT=120
WAITED=0
while ! curl -s "http://localhost:${HOST_CDP_PORT:-9224}/json/version" >/dev/null 2>&1; do
    sleep 2
    WAITED=$((WAITED + 2))
    if [ $WAITED -ge $MAX_WAIT ]; then
        log_error "CDP not ready after ${MAX_WAIT}s"
        exit 1
    fi
done
log_info "CDP ready"

# Run the Python script inside the griddly-ray-worker-tinker container.
log_info "Running Tinker training..."
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
    -e RAY_ADDRESS="${RAY_ADDRESS:-ray://griddly-ray-head:10001}" \
    -e TINKER_API_KEY="${TINKER_API_KEY}" \
    -e CDP_URL="${CDP_URL:-http://griddly-android-world:9224}" \
    -e ADB_HOST="${ADB_HOST:-griddly-android-world:5555}" \
    -e W8RL_TINKER_RAY_TIMEOUT_S="${W8RL_TINKER_RAY_TIMEOUT_S:-900}" \
    -e W8RL_D2C_GROUND_TRUTH="${W8RL_D2C_GROUND_TRUTH:-0}" \
    -e W8RL_D2C_INLINE_IMAGES="${W8RL_D2C_INLINE_IMAGES:-0}" \
    griddly-ray-worker-tinker \
    python scripts/run_design2code_tinker.py \
        ${INSTANCE_ID:+--instance-id "${INSTANCE_ID}"} \
        "${EXTRA_ARGS[@]}"

log_info "Tinker training complete"
