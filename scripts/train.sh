#!/usr/bin/env bash
#
# Flexible training script for W8-RL tasks
#
# Usage:
#   # Direct paths (recommended for external mounts)
#   ./scripts/train.sh --task-dir /mnt/data/my_tasks [options]
#   ./scripts/train.sh --task-dir /mnt/data/my_tasks --policy-config /mnt/data/policy.json
#
#   # Shortcut for w8_storage (convenience)
#   ./scripts/train.sh @design2code [options]
#   ./scripts/train.sh @swebench --dry-run --verbose
#
# The @ prefix is a shortcut that expands to:
#   --task-dir w8_storage/<name>/tasks
#   --policy-config w8_storage/<name>/policy.json (if exists)
#   --benchmark-config w8_storage/<name>/config.json (if exists)
#
# Examples:
#   ./scripts/train.sh --task-dir /mnt/external/tasks --num-steps 100
#   ./scripts/train.sh @design2code --policy stub --dry-run
#   ./scripts/train.sh --task-dir ./my_tasks --policy-config ./my_policy.json
#

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*" >&2; }
log_step() { echo -e "${GREEN}[STEP]${NC} $*"; }

show_help() {
    echo "Usage: $0 [--task-dir <path>] [options]"
    echo ""
    echo "Required (one of):"
    echo "  --task-dir <path>     Directory containing task subdirectories"
    echo "  @<name>               Shortcut for w8_storage/<name>/"
    echo ""
    echo "Optional:"
    echo "  --policy-config <path>    Path to policy.json"
    echo "  --benchmark-config <path> Path to config.json with defaults"
    echo ""
    echo "Examples:"
    echo "  $0 --task-dir /mnt/data/my_tasks --num-steps 100"
    echo "  $0 @design2code --policy stub --dry-run"
    echo "  $0 --task-dir ./tasks --policy-config ./policy.json"
    echo ""
    echo "Available w8_storage shortcuts:"
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
    if [[ -d "${PROJECT_ROOT}/w8_storage" ]]; then
        for dir in "${PROJECT_ROOT}"/w8_storage/*/; do
            if [[ -d "${dir}tasks" ]]; then
                name=$(basename "$dir")
                task_count=$(find "${dir}tasks" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
                echo "  @$name ($task_count tasks)"
            fi
        done
    fi
    echo ""
    echo "All other options are passed to train_tinker.py."
    echo "Run '$0 --task-dir <path> --help' for training options."
}

# Script and project paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/.env"
    set +a
fi

TRAINING_PROVIDER="${TRAINING_PROVIDER:-Tinker}"
TRAINING_ALGORITHM="${TRAINING_ALGORITHM:-GRPO with grouped rollouts and browser CDP rewards}"

# Parse arguments to extract paths
TASK_DIR=""
POLICY_CONFIG=""
BENCHMARK_CONFIG=""
BENCHMARK_DIR=""
REMAINING_ARGS=()
EXPAND_SHORTCUT=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            exit 0
            ;;
        @*)
            # Shortcut: @design2code expands to w8_storage/design2code/
            EXPAND_SHORTCUT="${1#@}"
            shift
            ;;
        --task-dir)
            TASK_DIR="$2"
            shift 2
            ;;
        --policy-config)
            POLICY_CONFIG="$2"
            shift 2
            ;;
        --benchmark-config)
            BENCHMARK_CONFIG="$2"
            shift 2
            ;;
        --benchmark-dir)
            BENCHMARK_DIR="$2"
            shift 2
            ;;
        *)
            REMAINING_ARGS+=("$1")
            shift
            ;;
    esac
done

# Expand shortcut if used
if [[ -n "$EXPAND_SHORTCUT" ]]; then
    SHORTCUT_DIR="${PROJECT_ROOT}/w8_storage/${EXPAND_SHORTCUT}"
    if [[ ! -d "$SHORTCUT_DIR" ]]; then
        log_error "Shortcut not found: @$EXPAND_SHORTCUT"
        log_error "Expected directory: $SHORTCUT_DIR"
        echo ""
        echo "Available shortcuts:"
        for dir in "${PROJECT_ROOT}"/w8_storage/*/; do
            if [[ -d "${dir}tasks" ]]; then
                echo "  @$(basename "$dir")"
            fi
        done
        exit 1
    fi

    # Set paths from shortcut
    [[ -z "$TASK_DIR" ]] && TASK_DIR="${SHORTCUT_DIR}/tasks"
    [[ -z "$POLICY_CONFIG" && -f "${SHORTCUT_DIR}/policy.json" ]] && POLICY_CONFIG="${SHORTCUT_DIR}/policy.json"
    [[ -z "$BENCHMARK_CONFIG" && -f "${SHORTCUT_DIR}/config.json" ]] && BENCHMARK_CONFIG="${SHORTCUT_DIR}/config.json"
    [[ -z "$BENCHMARK_DIR" ]] && BENCHMARK_DIR="$SHORTCUT_DIR"

    log_info "Expanded @$EXPAND_SHORTCUT:"
    log_info "  task-dir: $TASK_DIR"
    [[ -n "$POLICY_CONFIG" ]] && log_info "  policy-config: $POLICY_CONFIG"
    [[ -n "$BENCHMARK_CONFIG" ]] && log_info "  benchmark-config: $BENCHMARK_CONFIG"
fi

# Validate task-dir is provided
if [[ -z "$TASK_DIR" ]]; then
    log_error "Missing required argument: --task-dir or @<shortcut>"
    echo ""
    show_help
    exit 1
fi

# Resolve to absolute paths
TASK_DIR=$(cd "$TASK_DIR" 2>/dev/null && pwd || echo "$TASK_DIR")
[[ -n "$POLICY_CONFIG" ]] && POLICY_CONFIG=$(cd "$(dirname "$POLICY_CONFIG")" 2>/dev/null && pwd)/$(basename "$POLICY_CONFIG") || true
[[ -n "$BENCHMARK_CONFIG" ]] && BENCHMARK_CONFIG=$(cd "$(dirname "$BENCHMARK_CONFIG")" 2>/dev/null && pwd)/$(basename "$BENCHMARK_CONFIG") || true
[[ -n "$BENCHMARK_DIR" ]] && BENCHMARK_DIR=$(cd "$BENCHMARK_DIR" 2>/dev/null && pwd || echo "$BENCHMARK_DIR") || true

# Validate paths exist
if [[ ! -d "$TASK_DIR" ]]; then
    log_error "Task directory not found: $TASK_DIR"
    exit 1
fi

if [[ -n "$POLICY_CONFIG" && ! -f "$POLICY_CONFIG" ]]; then
    log_error "Policy config not found: $POLICY_CONFIG"
    exit 1
fi

# Count tasks
TASK_COUNT=$(find "$TASK_DIR" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)

log_info "Task directory: $TASK_DIR ($TASK_COUNT tasks)"
[[ -n "$POLICY_CONFIG" ]] && log_info "Policy config: $POLICY_CONFIG"
[[ -n "$BENCHMARK_CONFIG" ]] && log_info "Benchmark config: $BENCHMARK_CONFIG"

# Load defaults from config.json if provided
DEFAULTS=""
if [[ -n "$BENCHMARK_CONFIG" && -f "$BENCHMARK_CONFIG" ]]; then
    log_info "Loading defaults from: $BENCHMARK_CONFIG"

    # Extract training defaults
    MODEL=$(jq -r '.training.model // empty' "$BENCHMARK_CONFIG")
    MAX_TOKENS=$(jq -r '.training.max_tokens // empty' "$BENCHMARK_CONFIG")
    GROUP_SIZE=$(jq -r '.training.group_size // empty' "$BENCHMARK_CONFIG")
    GROUPS_PER_BATCH=$(jq -r '.training.groups_per_batch // empty' "$BENCHMARK_CONFIG")
    LEARNING_RATE=$(jq -r '.training.learning_rate // empty' "$BENCHMARK_CONFIG")
    LORA_RANK=$(jq -r '.training.lora_rank // empty' "$BENCHMARK_CONFIG")
    NUM_STEPS=$(jq -r '.training.num_steps // empty' "$BENCHMARK_CONFIG")
    ROLLOUT_TIMEOUT=$(jq -r '.training.rollout_timeout // empty' "$BENCHMARK_CONFIG")
    MAX_CONCURRENT=$(jq -r '.training.max_concurrent // empty' "$BENCHMARK_CONFIG")

    # Extract sampling defaults
    HARD_TASK_BIAS=$(jq -r '.sampling.hard_task_bias // empty' "$BENCHMARK_CONFIG")
    HARD_THRESHOLD=$(jq -r '.sampling.hard_threshold // empty' "$BENCHMARK_CONFIG")
    WEIGHTED_SAMPLING=$(jq -r '.sampling.weighted_sampling // empty' "$BENCHMARK_CONFIG")

    # Extract output defaults
    OUTPUT_DIR=$(jq -r '.output.dir // empty' "$BENCHMARK_CONFIG")
    SAVE_EVERY=$(jq -r '.output.save_every // empty' "$BENCHMARK_CONFIG")

    # Build defaults string (only for non-empty values)
    [[ -n "$MODEL" ]] && DEFAULTS="$DEFAULTS --model $MODEL"
    [[ -n "$MAX_TOKENS" ]] && DEFAULTS="$DEFAULTS --max-tokens $MAX_TOKENS"
    [[ -n "$GROUP_SIZE" ]] && DEFAULTS="$DEFAULTS --group-size $GROUP_SIZE"
    [[ -n "$GROUPS_PER_BATCH" ]] && DEFAULTS="$DEFAULTS --groups-per-batch $GROUPS_PER_BATCH"
    [[ -n "$LEARNING_RATE" ]] && DEFAULTS="$DEFAULTS --learning-rate $LEARNING_RATE"
    [[ -n "$LORA_RANK" ]] && DEFAULTS="$DEFAULTS --lora-rank $LORA_RANK"
    [[ -n "$NUM_STEPS" ]] && DEFAULTS="$DEFAULTS --num-steps $NUM_STEPS"
    [[ -n "$ROLLOUT_TIMEOUT" ]] && DEFAULTS="$DEFAULTS --rollout-timeout $ROLLOUT_TIMEOUT"
    [[ -n "$MAX_CONCURRENT" ]] && DEFAULTS="$DEFAULTS --max-concurrent $MAX_CONCURRENT"
    [[ -n "$HARD_TASK_BIAS" ]] && DEFAULTS="$DEFAULTS --hard-task-bias $HARD_TASK_BIAS"
    [[ -n "$HARD_THRESHOLD" ]] && DEFAULTS="$DEFAULTS --hard-threshold $HARD_THRESHOLD"
    [[ "$WEIGHTED_SAMPLING" == "false" ]] && DEFAULTS="$DEFAULTS --no-weighted-sampling"
    [[ -n "$OUTPUT_DIR" ]] && DEFAULTS="$DEFAULTS --output-dir $OUTPUT_DIR"
    [[ -n "$SAVE_EVERY" ]] && DEFAULTS="$DEFAULTS --save-every $SAVE_EVERY"
fi

# Detect Docker GID for socket access
export DOCKER_GID="${DOCKER_GID:-$(stat -c '%g' /var/run/docker.sock 2>/dev/null || echo '118')}"

# Container paths and volume mounts
# For @shortcuts: Use pre-mounted /home/ray/app/w8_storage (from docker-compose.ray.yml)
# For explicit paths: Add volume mounts to /data/
CONTAINER_TASK_DIR=""
CONTAINER_POLICY_CONFIG=""
CONTAINER_BENCHMARK_CONFIG=""
CONTAINER_BENCHMARK_DIR=""
VOLUME_MOUNTS=""

if [[ -n "$EXPAND_SHORTCUT" ]]; then
    # @shortcuts use pre-mounted w8_storage in Ray cluster containers
    CONTAINER_TASK_DIR="/home/ray/app/w8_storage/${EXPAND_SHORTCUT}/tasks"
    [[ -n "$POLICY_CONFIG" ]] && CONTAINER_POLICY_CONFIG="/home/ray/app/w8_storage/${EXPAND_SHORTCUT}/policy.json"
    [[ -n "$BENCHMARK_CONFIG" ]] && CONTAINER_BENCHMARK_CONFIG="/home/ray/app/w8_storage/${EXPAND_SHORTCUT}/config.json"
    [[ -n "$BENCHMARK_DIR" ]] && CONTAINER_BENCHMARK_DIR="/home/ray/app/w8_storage/${EXPAND_SHORTCUT}"
    # No additional volume mounts needed - w8_storage is already mounted
else
    # Explicit paths: Add volume mounts
    # NOTE: These mounts only work for the docker compose run container, not Ray actors
    CONTAINER_TASK_DIR="/data/tasks"
    VOLUME_MOUNTS="-v ${TASK_DIR}:${CONTAINER_TASK_DIR}:ro"

    if [[ -n "$POLICY_CONFIG" ]]; then
        CONTAINER_POLICY_CONFIG="/data/policy.json"
        VOLUME_MOUNTS="$VOLUME_MOUNTS -v ${POLICY_CONFIG}:${CONTAINER_POLICY_CONFIG}:ro"
    fi

    if [[ -n "$BENCHMARK_CONFIG" ]]; then
        CONTAINER_BENCHMARK_CONFIG="/data/config.json"
        VOLUME_MOUNTS="$VOLUME_MOUNTS -v ${BENCHMARK_CONFIG}:${CONTAINER_BENCHMARK_CONFIG}:ro"
    fi

    if [[ -n "$BENCHMARK_DIR" ]]; then
        CONTAINER_BENCHMARK_DIR="/data/benchmark"
        VOLUME_MOUNTS="$VOLUME_MOUNTS -v ${BENCHMARK_DIR}:${CONTAINER_BENCHMARK_DIR}:ro"
    fi
fi

# Build the command with container paths
CMD="python scripts/train_tinker.py --task-dir $CONTAINER_TASK_DIR"
[[ -n "$CONTAINER_POLICY_CONFIG" ]] && CMD="$CMD --policy-config $CONTAINER_POLICY_CONFIG"
[[ -n "$CONTAINER_BENCHMARK_CONFIG" ]] && CMD="$CMD --benchmark-config $CONTAINER_BENCHMARK_CONFIG"
[[ -n "$CONTAINER_BENCHMARK_DIR" ]] && CMD="$CMD --benchmark-dir $CONTAINER_BENCHMARK_DIR"
[[ -n "$DEFAULTS" ]] && CMD="$CMD $DEFAULTS"
[[ ${#REMAINING_ARGS[@]} -gt 0 ]] && CMD="$CMD ${REMAINING_ARGS[*]}"

log_info "Command:"
echo "$CMD"
echo ""

TRAIN_MODEL=$(echo "$CMD" | sed -n 's/.*--model \([^ ]*\).*/\1/p')
TRAIN_POLICY=$(echo "$CMD" | sed -n 's/.*--policy \([^ ]*\).*/\1/p')
if echo "$CMD" | grep -q -- "--no-weighted-sampling"; then
    SAMPLING_ALGORITHM="uniform task sampling"
else
    SAMPLING_ALGORITHM="difficulty-weighted hard-task sampling"
fi

log_step "Resolved training configuration"
log_info "Provider: ${TRAINING_PROVIDER}"
log_info "Model: ${TRAIN_MODEL:-framework default}"
log_info "Policy backend: ${TRAIN_POLICY:-tinker}"
log_info "Algorithm: ${TRAINING_ALGORITHM}"
log_info "Sampling: ${SAMPLING_ALGORITHM}"
log_info "Task directory: ${TASK_DIR}"
log_info "Task count: ${TASK_COUNT}"
log_info "Output command: ${CMD}"
echo ""

# Check if using stub policy (skip CLIP server for stub)
USING_STUB=false
for arg in "${REMAINING_ARGS[@]:-}"; do
    if [[ "$arg" == "stub" ]]; then
        # Check if previous arg was --policy
        USING_STUB=true
        break
    fi
done
# Also check in the args string
if echo "${REMAINING_ARGS[*]:-}" | grep -q "\-\-policy stub"; then
    USING_STUB=true
fi

# === TINKER PREFLIGHT CHECK ===
# Verify Tinker API is accessible before starting infrastructure
if [[ "$USING_STUB" != "true" ]]; then
    log_info "Checking Tinker API availability..."

    # Check for API key
    if [[ -z "${TINKER_API_KEY:-}" ]]; then
        # Try loading from .env
        if [[ -f "${PROJECT_ROOT}/.env" ]]; then
            # shellcheck disable=SC1091
            set -a; source "${PROJECT_ROOT}/.env" 2>/dev/null; set +a
        fi
    fi

    if [[ -z "${TINKER_API_KEY:-}" ]]; then
        log_error "TINKER_API_KEY not set. Add it to .env file:"
        log_error "  echo 'TINKER_API_KEY=tml-your-key-here' >> .env"
        exit 1
    fi

    # Make a simple API call to check availability
    # This uses the session endpoint which is lightweight
    TINKER_CHECK=$(curl -s -w "%{http_code}" -o /tmp/tinker_check.json \
        -H "x-api-key: ${TINKER_API_KEY}" \
        -H "Content-Type: application/json" \
        -X POST \
        "https://tinker.thinkingmachines.dev/services/tinker-prod/api/v1/session_heartbeat" \
        -d '{"session_id": "preflight-check"}' \
        --connect-timeout 10 \
        --max-time 15 2>/dev/null || echo "000")

    if [[ "$TINKER_CHECK" == "000" ]]; then
        log_error "Cannot reach Tinker API. Check your internet connection."
        exit 1
    elif [[ "$TINKER_CHECK" == "401" ]] || [[ "$TINKER_CHECK" == "403" ]]; then
        log_error "Invalid TINKER_API_KEY. Check your API key in .env"
        exit 1
    elif [[ "$TINKER_CHECK" == "200" ]] || [[ "$TINKER_CHECK" == "404" ]]; then
        # 200 = success, 404 = session not found (expected for preflight)
        log_info "Tinker API is accessible"
    else
        log_warn "Tinker API returned status $TINKER_CHECK - proceeding anyway"
    fi

    rm -f /tmp/tinker_check.json
fi

# Start Ray infrastructure
log_info "Starting Ray head..."
docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-ray-head

# Wait for Ray head to be healthy
log_info "Waiting for Ray head to be healthy..."
for i in {1..30}; do
    if docker compose -f docker-compose.ray.yml --profile standalone exec -T griddly-ray-head ray status >/dev/null 2>&1; then
        log_info "Ray head is ready"
        break
    fi
    sleep 2
done

# Start CLIP server if not using stub policy
if [[ "$USING_STUB" != "true" ]]; then
    log_info "Starting CLIP server (this may take a moment on first run)..."
    docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-clip-server

    # Wait for CLIP server to be healthy (use Ray client protocol for cross-container)
    log_info "Waiting for CLIP server to be ready..."
    for i in {1..60}; do
        if docker compose -f docker-compose.ray.yml --profile standalone exec -T griddly-clip-server \
            python -c "import ray; ray.init(address='ray://griddly-ray-head:10001', namespace='w8rl', ignore_reinit_error=True); ray.get_actor('clip_server', namespace='w8rl')" >/dev/null 2>&1; then
            log_info "CLIP server is ready"
            break
        fi
        sleep 2
    done
else
    log_info "Skipping CLIP server (stub policy)"
fi

# Start griddly-android-world for visual rendering
log_info "Starting Android emulator..."
docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-android-world

# Wait for griddly-android-world to be healthy
log_info "Waiting for Android emulator to be ready..."
for i in {1..60}; do
    if curl -sf "http://localhost:${HOST_CDP_PORT:-9224}/json/version" >/dev/null 2>&1; then
        log_info "Android emulator is ready"
        break
    fi
    sleep 2
done

# Run training inside Docker container
log_info "Starting training in Docker container..."

# shellcheck disable=SC2086
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  -e RAY_ADDRESS=ray://griddly-ray-head:10001 \
  -e RAY_NAMESPACE=w8rl \
  -e CDP_URL=http://griddly-android-world:9224 \
  -e ANDROID_CONTAINER=griddly-android-world \
  -e DOCKER_NETWORK=griddly-ray-w8-rl \
  -e SKIP_ADB_RESET=1 \
  $VOLUME_MOUNTS \
  griddly-ray-worker-tinker bash -c "$CMD"
