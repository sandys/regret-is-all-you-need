#!/usr/bin/env bash
#
# Train Design2Code with Tinker RL using GRPO.
#
# This script performs actual RL training with gradient updates, unlike
# run_design2code_tinker.sh which only does rollouts.
#
# Usage:
#   ./scripts/train_design2code_tinker.sh --task-dir /path/to/tasks [OPTIONS]
#
# Examples:
#   # Train with stub policy (for testing flow without API)
#   ./scripts/train_design2code_tinker.sh --task-dir tasks --policy stub --num-steps 2
#
#   # Train with real Tinker API
#   export TINKER_API_KEY='your-key'
#   ./scripts/train_design2code_tinker.sh --task-dir tasks --num-steps 10
#
#   # Full training with DeepCoder hyperparameters
#   ./scripts/train_design2code_tinker.sh \
#       --task-dir tasks \
#       --model Qwen/Qwen3-4B-Instruct-2507 \
#       --group-size 8 \
#       --groups-per-batch 4 \
#       --learning-rate 4e-5 \
#       --num-steps 100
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
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# Require --task-dir
if [ "${HAS_TASK_DIR}" = false ]; then
    log_error "--task-dir is required"
    echo ""
    echo "Usage: $0 --task-dir /path/to/tasks [OPTIONS]"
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

log_info "Training Design2Code with Tinker GRPO"
log_info "Args: ${EXTRA_ARGS[*]:-none}"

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
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world

# Wait for Ray head to be ready
log_info "Waiting for Ray head..."
MAX_WAIT=60
WAITED=0
while ! docker compose -f docker-compose.ray.yml exec -T ray-head ray status >/dev/null 2>&1; do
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
while ! curl -s http://localhost:9224/json/version >/dev/null 2>&1; do
    sleep 2
    WAITED=$((WAITED + 2))
    if [ $WAITED -ge $MAX_WAIT ]; then
        log_error "CDP not ready after ${MAX_WAIT}s"
        exit 1
    fi
done
log_info "CDP ready"

# Run the training script inside ray-worker container
log_info "Starting Tinker GRPO training..."
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
    -e RAY_ADDRESS="${RAY_ADDRESS:-ray://ray-head:10001}" \
    -e TINKER_API_KEY="${TINKER_API_KEY}" \
    -e CDP_URL="${CDP_URL:-ws://android-world:9224}" \
    -e ADB_HOST="${ADB_HOST:-container:android-world}" \
    -e W8RL_TINKER_RAY_TIMEOUT_S="${W8RL_TINKER_RAY_TIMEOUT_S:-900}" \
    -e W8RL_D2C_GROUND_TRUTH="${W8RL_D2C_GROUND_TRUTH:-0}" \
    -e W8RL_D2C_INLINE_IMAGES="${W8RL_D2C_INLINE_IMAGES:-0}" \
    ray-worker-tinker \
    python scripts/train_design2code_tinker.py \
        "${EXTRA_ARGS[@]}"

log_info "Tinker GRPO training complete"

# Show output location
OUTPUT_DIR="${PROJECT_ROOT}/output/tinker_train"
if [ -d "${OUTPUT_DIR}" ]; then
    log_info "Results saved to: ${OUTPUT_DIR}"
    log_info "Metrics: ${OUTPUT_DIR}/metrics.jsonl"
    log_info "Summary: ${OUTPUT_DIR}/training_summary.json"
fi
