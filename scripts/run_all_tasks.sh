#!/bin/bash
#
# Run Griddly tasks with the full Docker-based Ray/Android flow.
#
# This script:
# 1. Verifies prerequisites (secrets, Docker, etc.)
# 2. Builds all containers (full stack)
# 3. Starts Ray head node (required for distributed Ray)
# 4. Starts Android emulator once
# 5. For each task:
#    a. Resets emulator via ADB userspace reboot (~10-15s) - FAST!
#    b. Runs the task in griddly-ray-worker container (connected to Ray head)
#    c. Falls back to container restart if userspace reboot fails
# 6. Cleans up at the end
#
# IMPORTANT: Ray head is REQUIRED. The dashboard uses HOST_RAY_DASHBOARD_PORT
# (8265 by default).
#
# PERFORMANCE: Uses ADB userspace reboot between tasks instead of full container
# restart. This reduces reset time from ~60s to ~10-15s per task.
#
# Usage:
#   ./scripts/run_all_tasks.sh [--limit N] [--skip-visual] [--task TASK_ID] [--force-rebuild] [--avd-rehydrate|--avd-cold-boot]
#   ./scripts/run_all_tasks.sh --tinker --regret-task-set regret_score/gemini-2.5-pro/regret_scores.json
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Load .env before assigning defaults so host ports and credentials can live
# in one place instead of being passed on every CLI invocation.
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

# Configuration
COMPOSE_FILE="docker-compose.ray.yml"
PROFILE="standalone"
EMULATOR_STARTUP_WAIT=120  # seconds to wait for emulator
EMULATOR_HEALTH_TIMEOUT=180  # max seconds to wait for healthy
SECRETS_FILE="secrets/gcp-service-account.json"

# Host ports are normally configured in .env. Container-internal ports remain
# unchanged.
export HOST_CDP_PORT="${HOST_CDP_PORT:-9224}"
export HOST_APPIUM_PORT="${HOST_APPIUM_PORT:-4723}"
export HOST_ANDROID_CONSOLE_PORT="${HOST_ANDROID_CONSOLE_PORT:-5554}"
export HOST_ANDROID_ADB_PORT="${HOST_ANDROID_ADB_PORT:-5555}"
export HOST_VNC_PORT="${HOST_VNC_PORT:-6080}"
export HOST_RAY_GCS_PORT="${HOST_RAY_GCS_PORT:-6379}"
export HOST_RAY_CLIENT_PORT="${HOST_RAY_CLIENT_PORT:-10001}"
export HOST_RAY_DASHBOARD_PORT="${HOST_RAY_DASHBOARD_PORT:-8265}"
export POLICY_EVAL_PROVIDER="${POLICY_EVAL_PROVIDER:-Gemini via Vertex AI}"
export POLICY_EVAL_ALGORITHM="${POLICY_EVAL_ALGORITHM:-LLM policy rollout with browser CDP grid rewards}"
export TRAINING_PROVIDER="${TRAINING_PROVIDER:-Tinker}"
export TRAINING_ALGORITHM="${TRAINING_ALGORITHM:-GRPO with grouped rollouts and browser CDP rewards}"
export OPENSPIEL_ALGORITHM="${OPENSPIEL_ALGORITHM:-OpenSpiel baseline}"

# Enable BuildKit for faster Docker builds
export DOCKER_BUILDKIT=1

# Detect Docker socket GID dynamically (varies by system: 118, 998, 999, etc.)
if [ -S /var/run/docker.sock ]; then
    export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
else
    export DOCKER_GID=998  # fallback
fi

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "${BLUE}[STEP]${NC} $1"
}

# Parse arguments
LIMIT=""
SKIP_VISUAL=""
TASKS=""
FORCE_REBUILD=""
DESIGN2CODE_OFFICIAL=""
MODEL=""
OPENSPIEL=""
TINKER=""
ALGO="random"
AVD_MODE="rehydrate"
SNAPSHOT_PATH=""
REGRET_TASK_SET=""

# Scheduler options (for coordinator_main)
SCHEDULER_TYPE=""
HORIZON_POLICY=""
MAX_EPISODES=""
MAX_STEPS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --limit)
            LIMIT="$2"
            shift 2
            ;;
        --visible)
            VISIBLE="1"
            shift
            ;;
        --skip-visual)
            SKIP_VISUAL="--skip-visual"
            shift
            ;;
        --task)
            TASKS="$2"
            shift 2
            ;;
        --force-rebuild)
            FORCE_REBUILD="1"
            shift
            ;;
        --design2code-official)
            DESIGN2CODE_OFFICIAL="--design2code-official"
            shift
            ;;
        --model)
            MODEL="--model $2"
            shift 2
            ;;
        --openspiel)
            OPENSPIEL="1"
            shift
            ;;
        --tinker)
            TINKER="1"
            shift
            ;;
        --policy)
            POLICY="$2"
            shift 2
            ;;
        --algo)
            ALGO="$2"
            shift 2
            ;;
        --avd-rehydrate)
            AVD_MODE="rehydrate"
            shift
            ;;
        --avd-cold-boot)
            AVD_MODE="cold"
            shift
            ;;
        --snapshot)
            SNAPSHOT_PATH="$2"
            shift 2
            ;;
        --regret-task-set)
            REGRET_TASK_SET="$2"
            shift 2
            ;;
        --scheduler-type)
            SCHEDULER_TYPE="$2"
            shift 2
            ;;
        --horizon-policy)
            HORIZON_POLICY="$2"
            shift 2
            ;;
        --max-episodes)
            MAX_EPISODES="$2"
            shift 2
            ;;
        --max-steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        --curriculum)
            CURRICULUM="$2"
            shift 2
            ;;
        --iterations-per-stage)
            ITERATIONS_PER_STAGE="$2"
            shift 2
            ;;
        --max-levels)
            MAX_LEVELS="$2"
            shift 2
            ;;
        --group-size)
            GROUP_SIZE="$2"
            shift 2
            ;;
        --max-steps-increase)
            MAX_STEPS_INCREASE="$2"
            shift 2
            ;;
        --learning-rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --lr-decay)
            LR_DECAY="$2"
            shift 2
            ;;
        --num-steps)
            NUM_STEPS="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --groups-per-batch)
            GROUPS_PER_BATCH="$2"
            shift 2
            ;;
        --max-tokens)
            MAX_TOKENS="$2"
            shift 2
            ;;
        --lora-rank)
            LORA_RANK="$2"
            shift 2
            ;;
        --shuffle-tasks)
            SHUFFLE_TASKS="1"
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--limit N] [--skip-visual] [--task TASK_ID] [--force-rebuild]"
            echo "       [--design2code-official] [--model MODEL] [--avd-rehydrate|--avd-cold-boot]"
            echo "       [--scheduler-type fifo|shds] [--horizon-policy fixed|bucketed]"
            echo "       [--max-episodes N] [--max-steps N] [--openspiel] [--tinker] [--algo ALGO]"
            echo "       [--regret-task-set regret_score/<model>/regret_scores.json]"
            exit 1
            ;;
    esac
done

if [ -n "$VISIBLE" ]; then
    export WEB_VNC=true
    log_info "Visible mode enabled (VNC on host port ${HOST_VNC_PORT})"
fi

if [ -n "$REGRET_TASK_SET" ] && [ -z "$TINKER" ]; then
    log_error "--regret-task-set is only valid with --tinker training mode"
    exit 1
fi
if [ -n "$REGRET_TASK_SET" ] && [ -n "$TASKS" ]; then
    log_error "Use either --task or --regret-task-set, not both"
    exit 1
fi
if [ -n "$REGRET_TASK_SET" ] && [ -n "$CURRICULUM" ] && [ "$CURRICULUM" != "none" ]; then
    log_error "--regret-task-set requires --curriculum none so JSON order is preserved"
    exit 1
fi

# Build scheduler args string (for future coordinator_main integration)
SCHEDULER_ARGS=""
if [ -n "$SCHEDULER_TYPE" ]; then
    SCHEDULER_ARGS="$SCHEDULER_ARGS --scheduler-type $SCHEDULER_TYPE"
fi
if [ -n "$HORIZON_POLICY" ]; then
    SCHEDULER_ARGS="$SCHEDULER_ARGS --horizon-policy $HORIZON_POLICY"
fi
if [ -n "$MAX_EPISODES" ]; then
    SCHEDULER_ARGS="$SCHEDULER_ARGS --max-episodes $MAX_EPISODES"
fi
if [ -n "$MAX_STEPS" ]; then
    SCHEDULER_ARGS="$SCHEDULER_ARGS --max-steps $MAX_STEPS"
fi

resolved_eval_model() {
    if [ -n "$MODEL" ]; then
        echo "${MODEL#--model }"
    elif [ -n "${GEMINI_MODEL:-}" ]; then
        echo "$GEMINI_MODEL"
    else
        echo "framework default"
    fi
}

resolved_training_model() {
    if [ -n "$MODEL" ]; then
        echo "${MODEL#--model }"
    elif [ -n "${TINKER_MODEL:-}" ]; then
        echo "$TINKER_MODEL"
    else
        echo "framework default"
    fi
}

log_run_configuration() {
    log_step "Resolved run configuration"
    if [ -n "$TINKER" ]; then
        log_info "Mode: training"
        log_info "Provider: ${TRAINING_PROVIDER}"
        log_info "Model: $(resolved_training_model)"
        log_info "Policy backend: ${POLICY:-tinker}"
        log_info "Algorithm: ${TRAINING_ALGORITHM}"
        log_info "Curriculum: ${CURRICULUM:-none}"
        if [ -n "$REGRET_TASK_SET" ]; then
            log_info "Task selection: regret task set ${REGRET_TASK_SET}"
        else
            log_info "Task selection: ${TASKS:-all tasks}"
        fi
        log_info "Limit: ${LIMIT:-none}"
        log_info "Training steps: ${NUM_STEPS:-framework default}"
        log_info "Group size: ${GROUP_SIZE:-framework default}"
        log_info "Groups per batch: ${GROUPS_PER_BATCH:-framework default}"
        log_info "Learning rate: ${LEARNING_RATE:-framework default}"
        log_info "LoRA rank: ${LORA_RANK:-framework default}"
    elif [ -n "$OPENSPIEL" ]; then
        log_info "Mode: OpenSpiel"
        log_info "Provider: OpenSpiel"
        log_info "Model: none"
        log_info "Algorithm: ${OPENSPIEL_ALGORITHM}"
        log_info "Task selection: ${TASKS:-OpenSpiel Griddly default}"
    else
        log_info "Mode: evaluation"
        log_info "Provider: ${POLICY_EVAL_PROVIDER}"
        log_info "Model: $(resolved_eval_model)"
        log_info "Algorithm: ${POLICY_EVAL_ALGORITHM}"
        log_info "Task selection: ${TASKS:-all tasks}"
        log_info "Limit: ${LIMIT:-none}"
    fi
    log_info "Visible noVNC: ${WEB_VNC:-false} (host port ${HOST_VNC_PORT})"
    log_info "CDP host port: ${HOST_CDP_PORT}"
    log_info "Ray dashboard: http://localhost:${HOST_RAY_DASHBOARD_PORT}"
    log_info "AVD mode: ${AVD_MODE}"
}

configure_avd_mode() {
    if [ "$AVD_MODE" = "cold" ]; then
        export EMULATOR_REHYDRATE_AVD=0
        export EMULATOR_SNAPSHOT_ENABLE=0
        export EMULATOR_WIPE_DATA=1
        log_warn "AVD mode: cold boot (no rehydrate, no snapshot, wipe data)"
    else
        export EMULATOR_REHYDRATE_AVD=1
        export EMULATOR_SNAPSHOT_ENABLE=1
        export EMULATOR_WIPE_DATA=0
        log_info "AVD mode: rehydrate + snapshot (fast quickboot if available)"
    fi
}

# Import an external snapshot file before starting the emulator
# This requires the griddly-android-world container to be running briefly
import_external_snapshot() {
    local snapshot_path="$1"

    if [ ! -f "$snapshot_path" ]; then
        log_error "Snapshot file not found: $snapshot_path"
        return 1
    fi

    log_info "Importing external snapshot from ${snapshot_path}..."

    # Start container briefly for import
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" up -d griddly-android-world

    # Wait for container to be ready
    local elapsed=0
    local max_wait=60
    while [ $elapsed -lt $max_wait ]; do
        if docker ps --filter "name=griddly-android-world" --filter "status=running" | grep -q griddly-android-world; then
            break
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done

    if [ $elapsed -ge $max_wait ]; then
        log_error "Container failed to start for snapshot import"
        return 1
    fi

    # Short wait for container to fully initialize
    sleep 5

    # Import the snapshot using snapshot_manager.sh
    local imported_name="imported_snapshot"
    if "$SCRIPT_DIR/snapshot_manager.sh" import "$snapshot_path" "$imported_name"; then
        log_success "Snapshot imported as '${imported_name}'"
        export EMULATOR_SNAPSHOT_NAME="$imported_name"
    else
        log_error "Failed to import snapshot"
        docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" stop griddly-android-world 2>/dev/null || true
        return 1
    fi

    # Stop container - it will be started fresh with the imported snapshot
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" stop griddly-android-world 2>/dev/null || true
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f griddly-android-world 2>/dev/null || true

    return 0
}

# =============================================================================
# PRE-FLIGHT CHECKS
# =============================================================================

# Check Gemini credentials exist
check_gemini_credentials() {
    log_info "Checking Gemini credentials..."

    if [ ! -f "$SECRETS_FILE" ]; then
        log_error "FATAL: Gemini credentials not found at $SECRETS_FILE"
        log_error ""
        log_error "This project requires Gemini via Vertex AI. No other LLM is permitted."
        log_error ""
        log_error "To fix:"
        log_error "  1. Ensure you have a GCP service account JSON file"
        log_error "  2. Copy it to: $PROJECT_DIR/$SECRETS_FILE"
        log_error ""
        exit 1
    fi

    # Verify it's valid JSON with project_id
    if ! python3 -c "import json; d=json.load(open('$SECRETS_FILE')); assert 'project_id' in d" 2>/dev/null; then
        log_error "FATAL: Invalid credentials file - missing project_id"
        exit 1
    fi

    local project_id=$(python3 -c "import json; print(json.load(open('$SECRETS_FILE'))['project_id'])")
    log_success "Gemini credentials OK (project: $project_id)"
}

# Check Docker is available
check_docker() {
    log_info "Checking Docker..."

    if ! command -v docker &> /dev/null; then
        log_error "FATAL: Docker not found"
        exit 1
    fi

    if ! docker info &> /dev/null; then
        log_error "FATAL: Docker daemon not running"
        exit 1
    fi

    log_success "Docker OK"
}

# Check required ports are available
# CRITICAL: This prevents "port already allocated" errors that waste time debugging
check_ports() {
    log_info "Checking required ports are available..."

    local ports=(
        "${HOST_ANDROID_CONSOLE_PORT}:Android emulator console"
        "${HOST_ANDROID_ADB_PORT}:Android emulator ADB"
        "${HOST_CDP_PORT}:CDP (Chrome DevTools Protocol)"
        "${HOST_RAY_DASHBOARD_PORT}:Ray dashboard"
        "${HOST_RAY_GCS_PORT}:Ray head GCS"
    )

    if [ -n "$VISIBLE" ]; then
        ports+=("${HOST_VNC_PORT}:noVNC")
    fi

    local port_in_use=false

    for port_desc in "${ports[@]}"; do
        local port="${port_desc%%:*}"
        local desc="${port_desc#*:}"

        # Check if port is in use (ss is more reliable than netstat)
        if ss -tuln 2>/dev/null | grep -q ":${port} "; then
            log_error "Port $port ($desc) is already in use"
            port_in_use=true
        fi
    done

    if [ "$port_in_use" = true ]; then
        log_error ""
        log_error "FATAL: Required ports are in use. Common causes:"
        log_error "  1. Previous containers still running: docker compose -f $COMPOSE_FILE --profile $PROFILE down"
        log_error "  2. Orphaned Griddly containers: docker rm -f \\
$(docker ps -aq --filter 'name=griddly-android' --filter 'name=griddly-ray')"
        log_error "  3. Other processes using these ports (check with: ss -tuln | grep <port>)"
        log_error ""
        exit 1
    fi

    log_success "All required ports available"
}

# Clean up any stale containers from previous runs
# CRITICAL: Prevents port conflicts and ensures clean state
cleanup_stale_containers() {
    log_info "Cleaning up any stale containers..."

    # Stop and remove any containers from this compose file
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" down --remove-orphans 2>/dev/null || true

    # Remove only orphaned Griddly android/ray containers.
    local stale_containers=$(docker ps -aq \
        --filter "name=griddly-android" \
        --filter "name=griddly-ray" \
        2>/dev/null)
    if [ -n "$stale_containers" ]; then
        log_warn "Found stale containers, removing..."
        echo "$stale_containers" | xargs -r docker rm -f 2>/dev/null || true
    fi

    # Remove any openhands runtime containers
    local openhands_containers=$(docker ps -aq --filter "name=openhands-runtime-" 2>/dev/null)
    if [ -n "$openhands_containers" ]; then
        log_warn "Found openhands runtime containers, removing..."
        echo "$openhands_containers" | xargs -r docker rm -f 2>/dev/null || true
    fi

    log_success "Stale containers cleaned up"
}

# Build FULL stack - Docker handles layer caching automatically
# CRITICAL: Must build full stack, never individual containers (see CLAUDE.md)
build_containers() {
    log_info "Building full Docker stack..."

    local build_args=""

    # Only use --no-cache if explicitly requested
    if [ -n "$FORCE_REBUILD" ]; then
        log_warn "Force rebuild requested (--force-rebuild) - this will rebuild ALL layers"
        build_args="--no-cache"
    fi

    # Build the FULL stack - never individual containers
    if ! docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" build $build_args; then
        log_error "FATAL: Failed to build Docker stack"
        exit 1
    fi

    log_success "Docker stack built (griddly-ray-head, griddly-ray-worker, griddly-android-world)"
}

# Start Ray head node - REQUIRED for distributed Ray
start_ray_head() {
    log_info "Starting Ray head node..."

    # Configure for standalone mode (using griddly-android-world)
    export ANDROID_CONTAINER="griddly-android-world"
    export CDP_URL="ws://griddly-android-world:9224"

    # Remove any existing container first
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f griddly-ray-head 2>/dev/null || true
    docker rm -f griddly-ray-head 2>/dev/null || true

    # Start Ray head
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" up -d griddly-ray-head

    # Wait for Ray head to be ready
    log_info "Waiting for Ray head to start..."
    local elapsed=0
    local max_wait=60

    while [ $elapsed -lt $max_wait ]; do
        # Check if Ray is accepting connections on port 6379
        if docker exec griddly-ray-head ray status 2>/dev/null | grep -q "Node status"; then
            log_success "Ray head is ready"

            # Verify dashboard is accessible
            sleep 2
            if curl -s "http://localhost:${HOST_RAY_DASHBOARD_PORT}/api/version" > /dev/null 2>&1; then
                log_success "Ray dashboard available at http://localhost:${HOST_RAY_DASHBOARD_PORT}"
            else
                log_warn "Ray dashboard not responding on :${HOST_RAY_DASHBOARD_PORT} (may need more time)"
            fi
            return 0
        fi

        echo -n "."
        sleep 2
        elapsed=$((elapsed + 2))
    done
    echo ""

    log_error "FATAL: Ray head failed to start within ${max_wait}s"
    docker logs griddly-ray-head --tail 30
    exit 1
}

# Check Ray head is running - fail fast if not
check_ray_head() {
    log_info "Verifying Ray head is running..."

    if ! docker ps --filter "name=griddly-ray-head" --filter "status=running" | grep -q griddly-ray-head; then
        log_error "FATAL: Ray head is not running"
        log_error "Ray is REQUIRED for this script. Start it with:"
        log_error "  docker compose -f $COMPOSE_FILE --profile $PROFILE up -d griddly-ray-head"
        exit 1
    fi

    # Verify Ray is accepting connections
    if ! docker exec griddly-ray-head ray status 2>/dev/null | grep -q "Node status"; then
        log_error "FATAL: Ray head is running but not accepting connections"
        exit 1
    fi

    log_success "Ray head is running and accepting connections"
}

# Verify the built container uses Gemini by instantiating the agent
# This catches configuration errors (missing credentials, wrong model) before task execution
verify_gemini_in_container() {
    log_info "Verifying Gemini configuration in container..."

    # Instantiate the agent to validate credentials and model configuration
    # This catches errors that a simple import would miss
    local model_check=$(docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm \
        -e RAY_ADDRESS=ray://griddly-ray-head:10001 \
        griddly-ray-worker \
        python3 -c "
from w8_rl.openhands.agent import OpenHandsAgent
agent = OpenHandsAgent()  # Validates credentials and model
print(f'OK: model={agent.model}, project={agent.gcp_project}')
agent.close()
" 2>&1)

    # Check for any error indicators
    if [[ "$model_check" == *"FATAL"* ]] || [[ "$model_check" == *"Error"* ]] || [[ "$model_check" == *"Traceback"* ]]; then
        log_error "FATAL: Gemini verification failed"
        log_error "$model_check"
        exit 1
    fi

    # Extract and display the success message
    local ok_line=$(echo "$model_check" | grep "^OK:" | tail -1)
    if [ -n "$ok_line" ]; then
        log_success "Gemini verified: $ok_line"
    else
        log_success "Container using Gemini"
    fi
}

# Cleanup function
cleanup() {
    if [ -n "$KEEP_STACK" ]; then
        log_info "KEEP_STACK set; leaving Docker stack running for post-eval scoring"
        return
    fi

    log_info "Cleaning up..."

    # Stop Android emulator
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" stop griddly-android-world 2>/dev/null || true
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f griddly-android-world 2>/dev/null || true

    # Stop Ray head (comment out to keep Ray running between script runs)
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" stop griddly-ray-head 2>/dev/null || true
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f griddly-ray-head 2>/dev/null || true

    # Remove any leftover task containers
    docker ps -a --filter "label=w8-rl.role=task" -q | xargs -r docker rm -f 2>/dev/null || true

    # Remove any stale openhands runtime containers
    docker ps -a --filter "name=openhands-runtime-" -q | xargs -r docker rm -f 2>/dev/null || true

    log_success "Cleanup complete"
}

# Trap cleanup on exit or common termination signals.
# SIGKILL cannot be trapped; stale cleanup still runs at next start.
trap cleanup EXIT
trap "log_warn \"Received termination signal; cleaning up...\"; cleanup; exit 1" SIGINT SIGTERM

# Start Android emulator and wait for healthy
start_emulator() {
    log_info "Starting Android emulator..."

    configure_avd_mode

    # Remove any existing container first
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f griddly-android-world 2>/dev/null || true

    # Start fresh
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" up -d griddly-android-world

    log_info "Waiting for emulator to start (${EMULATOR_STARTUP_WAIT}s initial wait)..."
    sleep 10  # Brief initial wait

    # Wait for healthy
    local elapsed=0
    local healthy=false

    while [ $elapsed -lt $EMULATOR_HEALTH_TIMEOUT ]; do
        local status=$(docker inspect --format='{{.State.Health.Status}}' griddly-android-world 2>/dev/null || echo "not_found")

        if [ "$status" = "healthy" ]; then
            healthy=true
            break
        elif [ "$status" = "not_found" ]; then
            log_error "Android container not found"
            return 1
        fi

        echo -n "."
        sleep 5
        elapsed=$((elapsed + 5))
    done
    echo ""

    if [ "$healthy" = true ]; then
        log_success "Android emulator is healthy (took ${elapsed}s)"

        # Check for WootzApp package
        log_info "Checking if WootzApp package is installed..."
        if docker exec griddly-android-world adb shell pm list packages | grep -q "com.wootzapp.web"; then
             log_success "WootzApp package (com.wootzapp.web) is installed."
        else
             log_warn "WootzApp package (com.wootzapp.web) is NOT installed."
        fi

        # Additional warmup for CDP
        log_info "Waiting for CDP endpoint..."
        sleep 10

        # Verify CDP is accessible AND it's WootzApp (not standard Chrome)
        local cdp_ok=false
        for i in {1..10}; do
            local browser_info=$(docker exec griddly-android-world curl -s http://localhost:9224/json/version 2>/dev/null)
            if [ -n "$browser_info" ]; then
                # Check for WootzApp (Chrome/127.x) - WootzApp is based on Chrome 127
                if echo "$browser_info" | grep -q "Chrome/127"; then
                    cdp_ok=true
                    local browser_version=$(echo "$browser_info" | python3 -c "import sys,json; print(json.load(sys.stdin).get('Browser','unknown'))" 2>/dev/null || echo "unknown")
                    log_success "CDP endpoint ready (WootzApp: $browser_version)"
                    break
                else
                    log_warn "CDP responding but unexpected browser (not WootzApp/Chrome 127)"
                    log_warn "Response: $browser_info"
                fi
            fi
            sleep 2
        done

        if [ "$cdp_ok" = true ]; then
            log_info "Waiting for ADB device..."
            docker exec griddly-android-world adb wait-for-device shell echo "Device ready"
            return 0
        else
            log_error "CDP endpoint not responding or wrong browser"
            log_error "Expected WootzApp (Chrome/127.x), check griddly-android-world container"
            return 1
        fi
    else
        log_error "Emulator did not become healthy within ${EMULATOR_HEALTH_TIMEOUT}s"
        docker logs griddly-android-world --tail 50
        return 1
    fi
}

# Stop Android emulator
stop_emulator() {
    if [ -n "$KEEP_STACK" ]; then
        log_info "KEEP_STACK set; leaving Android emulator running for post-eval scoring"
        return
    fi

    log_info "Stopping Android emulator..."
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" stop griddly-android-world 2>/dev/null || true
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f griddly-android-world 2>/dev/null || true
    log_success "Emulator stopped"
}

# Reset Android emulator using ADB userspace reboot (FAST - ~10-15s)
# This is much faster than full container restart (~60s)
# Falls back to container restart if userspace reboot fails
reset_emulator() {
    log_info "Resetting Android emulator via userspace reboot..."

    local adb_host="griddly-android-world:5555"
    local cdp_host="griddly-android-world"
    local cdp_port="9224"
    local timeout_s=30

    # Run userspace reboot from griddly-ray-worker container (which has ADB installed)
    local reset_result=$(docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm \
        -e RAY_ADDRESS=ray://griddly-ray-head:10001 \
        --no-deps \
        griddly-ray-worker \
        python3 -c "
import asyncio
from w8_rl.rollout.env_reset import userspace_reset_environment

async def main():
    success, metrics = await userspace_reset_environment(
        adb_host='$adb_host',
        cdp_host='$cdp_host',
        cdp_port=$cdp_port,
        userspace_reboot_timeout_s=$timeout_s,
        browser_package='com.wootzapp.web',
        browser_activity='com.aspect.chromium.ChromiumMain',
        initial_url='about:blank',
    )
    if success:
        print(f'OK: reset_time={metrics.reset_time_ms}ms, cdp_attempts={metrics.cdp_reconnect_attempts}')
    else:
        print(f'FAILED: reset_time={metrics.reset_time_ms}ms, userspace={metrics.userspace_reboot_success}, fallback={metrics.app_reset_fallback}')
    return success

result = asyncio.run(main())
exit(0 if result else 1)
" 2>&1)

    local exit_code=$?

    if [ $exit_code -eq 0 ] && echo "$reset_result" | grep -q "^OK:"; then
        local reset_info=$(echo "$reset_result" | grep "^OK:" | tail -1)
        log_success "Emulator reset via userspace reboot: $reset_info"

        # Brief warmup for CDP after reset
        sleep 5

        # Verify CDP is accessible
        if docker exec griddly-android-world curl -s http://localhost:9224/json/version | grep -q "Chrome/127"; then
            log_success "CDP endpoint ready after reset"
            return 0
        else
            log_warn "CDP not responding after userspace reboot, falling back to container restart"
        fi
    else
        log_warn "Userspace reboot failed, falling back to container restart"
        log_warn "Result: $reset_result"
    fi

    # Fallback: full container restart
    log_info "Performing full container restart (fallback)..."
    stop_emulator
    if start_emulator; then
        return 0
    else
        return 1
    fi
}

# Push Griddly configuration for a specific task
push_griddly_config() {
    local task_id="$1"
    local yaml_src="$PROJECT_DIR/tasks/$task_id/griddly.yaml"
    local android_container="${ANDROID_CONTAINER:-griddly-android-world}"
    
    if [ ! -f "$yaml_src" ]; then
        log_warn "Griddly config not found at $yaml_src"
        return
    fi
    
    log_info "Pushing Griddly config for $task_id..."
    
    # 1. Copy to container /tmp
    if ! docker cp "$yaml_src" "$android_container:/tmp/griddly.yaml"; then
        log_error "Failed to copy config to $android_container container"
        return 1
    fi
    
    # 2. ADB Push to app storage
    # Ensure dir exists
    if ! docker exec "$android_container" adb -s emulator-5554 shell mkdir -p "/storage/emulated/0/Android/data/com.wootzapp.web/files/griddly"; then
        log_error "Failed to create griddly directory on device"
        return 1
    fi
    
    # Push file
    if ! docker exec "$android_container" adb -s emulator-5554 push /tmp/griddly.yaml "/storage/emulated/0/Android/data/com.wootzapp.web/files/griddly/."; then
        log_error "Failed to push griddly.yaml to device"
        return 1
    fi
    
    log_success "Config pushed for $task_id"
}

# Run a single task
run_task() {
    local task_id="$1"

    log_info "============================================================"
    log_info "RUNNING TASK: $task_id"
    log_info "============================================================"
    log_info "Provider: ${POLICY_EVAL_PROVIDER}"
    log_info "Model: $(resolved_eval_model)"
    log_info "Algorithm: ${POLICY_EVAL_ALGORITHM}"

    # Run in griddly-ray-worker container, connected to Ray head
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm \
        --user root \
        -e DOCKER_BUILDKIT=1 \
        -e RAY_ADDRESS=ray://griddly-ray-head:10001 \
        griddly-ray-worker \
        w8-rl execute --task "$task_id" $SKIP_VISUAL $DESIGN2CODE_OFFICIAL $MODEL --output /home/ray/app/output

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        log_success "Task $task_id completed successfully"
    else
        log_error "Task $task_id failed with exit code $exit_code"
    fi

    return $exit_code
}

# Run OpenSpiel task
run_openspiel() {
    log_info "============================================================"
    log_info "RUNNING OPENSPIEL GRIDDLY"
    log_info "============================================================"

    # Ensure OpenSpiel source is available (for algorithms)
    local open_spiel_src="$PROJECT_DIR/open_spiel"
    if [ ! -d "$open_spiel_src/open_spiel" ]; then
        log_warn "OpenSpiel source not found in $open_spiel_src. Cloning..."
        git clone --depth 1 https://github.com/deepmind/open_spiel.git "$open_spiel_src" || {
            log_error "Failed to clone OpenSpiel"
            return 1
        }
        log_success "OpenSpiel source cloned"
    fi

    # Run inside griddly-ray-worker container
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm \
        --user root \
        -e PYTHONPATH="/home/ray/app:/home/ray/app/open_spiel" \
        griddly-ray-worker \
        bash -c "pip install open-spiel tensorflow && python3 /home/ray/app/scripts/play_griddly_openspiel.py"

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        log_success "OpenSpiel Griddly run completed successfully"
    else
        log_error "OpenSpiel Griddly run failed with exit code $exit_code"
    fi

    return $exit_code
}

# Run Tinker task
run_tinker() {
    log_info "============================================================"
    log_info "RUNNING TINKER GRIDDLY"
    log_info "============================================================"

    # Load .env variables if present
    if [ -f .env ]; then
        log_info "Loading .env variables..."
        set -a
        # shellcheck disable=SC1091
        . ./.env
        set +a
    fi

    # Default Tinker model if not set. This must be a model that supports sampling.
    TINKER_MODEL="${TINKER_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"

    # Build command args
    PY_ARGS="--task-dir tasks"
    if [ -n "$REGRET_TASK_SET" ]; then
        local container_regret_task_set="$REGRET_TASK_SET"
        case "$REGRET_TASK_SET" in
            "$PROJECT_DIR"/*)
                container_regret_task_set="/home/ray/app/${REGRET_TASK_SET#$PROJECT_DIR/}"
                ;;
        esac
        PY_ARGS="$PY_ARGS --regret-task-set $container_regret_task_set"
    fi
    if [ -n "$TASKS" ]; then
        PY_ARGS="$PY_ARGS --task-id $TASKS"
        # Explicitly push the config for this task
        push_griddly_config "$TASKS"
    fi
    if [ -n "$LIMIT" ]; then
        PY_ARGS="$PY_ARGS --limit $LIMIT"
    fi
    if [ -n "$POLICY" ]; then
        PY_ARGS="$PY_ARGS --policy $POLICY"
    fi
    if [ -n "$MODEL" ]; then
        PY_ARGS="$PY_ARGS $MODEL"
    else
        PY_ARGS="$PY_ARGS --model $TINKER_MODEL"
    fi

    # Curriculum & Hyperparameters
    if [ -n "$CURRICULUM" ]; then
        PY_ARGS="$PY_ARGS --curriculum $CURRICULUM"
    fi
    if [ -n "$ITERATIONS_PER_STAGE" ]; then
        PY_ARGS="$PY_ARGS --iterations-per-stage $ITERATIONS_PER_STAGE"
    fi
    if [ -n "$MAX_LEVELS" ]; then
        PY_ARGS="$PY_ARGS --max-levels $MAX_LEVELS"
    fi
    if [ -n "$GROUP_SIZE" ]; then
        PY_ARGS="$PY_ARGS --group-size $GROUP_SIZE"
    fi
    if [ -n "$MAX_STEPS_INCREASE" ]; then
        PY_ARGS="$PY_ARGS --max-steps-increase $MAX_STEPS_INCREASE"
    fi
    if [ -n "$LEARNING_RATE" ]; then
        PY_ARGS="$PY_ARGS --learning-rate $LEARNING_RATE"
    fi
    if [ -n "$LR_DECAY" ]; then
        PY_ARGS="$PY_ARGS --lr-decay $LR_DECAY"
    fi
    if [ -n "$NUM_STEPS" ]; then
        PY_ARGS="$PY_ARGS --num-steps $NUM_STEPS"
    fi
    if [ -n "$OUTPUT_DIR" ]; then
        PY_ARGS="$PY_ARGS --output-dir $OUTPUT_DIR"
    fi
    if [ -n "$GROUPS_PER_BATCH" ]; then
        PY_ARGS="$PY_ARGS --groups-per-batch $GROUPS_PER_BATCH"
    fi
    if [ -n "$MAX_TOKENS" ]; then
        PY_ARGS="$PY_ARGS --max-tokens $MAX_TOKENS"
    fi
    if [ -n "$LORA_RANK" ]; then
        PY_ARGS="$PY_ARGS --lora-rank $LORA_RANK"
    fi
    if [ -n "$SHUFFLE_TASKS" ]; then
        PY_ARGS="$PY_ARGS --shuffle-tasks"
    fi
    if [ -n "$MAX_STEPS" ]; then
        PY_ARGS="$PY_ARGS --max-steps $MAX_STEPS"
    fi

    log_step "Training command configuration"
    log_info "Provider: ${TRAINING_PROVIDER}"
    log_info "Model: $(resolved_training_model)"
    log_info "Policy backend: ${POLICY:-tinker}"
    log_info "Algorithm: ${TRAINING_ALGORITHM}"
    log_info "Curriculum: ${CURRICULUM:-none}"
    log_info "Regret task set: ${REGRET_TASK_SET:-none}"
    log_info "Python args: $PY_ARGS"

    # Run inside griddly-ray-worker container
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm \
        --user root \
        -e RAY_ADDRESS=ray://griddly-ray-head:10001 \
        -e CDP_URL=http://griddly-android-world:9224 \
        -e ANDROID_CONTAINER=griddly-android-world \
        -e DOCKER_NETWORK=griddly-ray-w8-rl \
        -e TINKER_API_KEY="${TINKER_API_KEY}" \
        -e TINKER_MODEL="${TINKER_MODEL}" \
        -e PYTHONPATH="/home/ray/app" \
        griddly-ray-worker-tinker \
        python3 /home/ray/app/scripts/train_griddly_tinker.py $PY_ARGS

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        log_success "Tinker Griddly run completed successfully"
    else
        log_error "Tinker Griddly run failed with exit code $exit_code"
    fi

    return $exit_code
}

# Main execution
main() {
    echo ""
    echo "============================================================"
    echo "       W8-RL FULL DOCKER EVALUATION (with Ray)"
    echo "============================================================"
    echo ""
    log_run_configuration
    echo ""

    # Pre-flight checks
    log_info "Step 0: Pre-flight checks..."
    check_docker
    if [ -z "$TINKER" ]; then
        check_gemini_credentials
    else
        log_info "Skipping Gemini credential check for Tinker/Stub Griddly mode"
    fi
    cleanup_stale_containers
    check_ports
    echo ""

    # Step 1: Build full Docker stack
    log_info "Step 1: Building Docker stack..."
    build_containers
    echo ""

    # Step 2: Start Ray head node (REQUIRED)
    log_info "Step 2: Starting Ray head..."
    start_ray_head
    echo ""

    # Step 2b: Verify Gemini is properly configured in container
    if [ -z "$TINKER" ]; then
        verify_gemini_in_container
        echo ""
    fi

    # Check for Tinker mode
    if [ -n "$TINKER" ]; then
        # Start emulator
        if ! start_emulator; then
            log_error "Failed to start emulator for Tinker"
            exit 1
        fi
        
        # Run Tinker
        if run_tinker; then
            stop_emulator
            exit 0
        else
            stop_emulator
            exit 1
        fi
    fi

    # Check for OpenSpiel mode
    if [ -n "$OPENSPIEL" ]; then
        # Start emulator
        if ! start_emulator; then
            log_error "Failed to start emulator for OpenSpiel"
            exit 1
        fi
        
        # Run OpenSpiel
        if run_openspiel; then
            stop_emulator
            exit 0
        else
            stop_emulator
            exit 1
        fi
    fi


    # Step 3: Get list of tasks
    log_info "Step 3: Getting list of tasks..."

    if [ -n "$TASKS" ]; then
        # Single task specified
        TASK_LIST="$TASKS"
    else
        # Get all task directories that have a Dockerfile
        TASK_LIST=$(find tasks/ -mindepth 2 -maxdepth 3 -name "Dockerfile" -exec dirname {} \; 2>/dev/null \
            | sed 's#^tasks/##' \
            | head -n ${LIMIT:-999})
    fi

    if [ -z "$TASK_LIST" ]; then
        log_error "No tasks found in tasks/ directory"
        exit 1
    fi

    TASK_COUNT=$(printf '%s\n' "$TASK_LIST" | sed '/^[[:space:]]*$/d' | wc -l)
    log_success "Found $TASK_COUNT tasks to run"
    printf '%s\n' "$TASK_LIST" | while IFS= read -r t; do
        [ -n "$t" ] && echo "  - $t"
    done
    echo ""

    # Step 3b: Import external snapshot if provided
    if [ -n "$SNAPSHOT_PATH" ]; then
        log_info "Step 3b: Importing external snapshot..."
        if ! import_external_snapshot "$SNAPSHOT_PATH"; then
            log_error "Failed to import external snapshot"
            exit 1
        fi
        echo ""
    fi

    # Step 4: Start emulator once (will reset between tasks)
    log_info "Step 4: Starting Android emulator..."
    if ! start_emulator; then
        log_error "Failed to start Android emulator"
        exit 1
    fi
    echo ""

    # Step 5: Run each task
    log_info "Step 5: Running tasks..."

    PASSED=0
    FAILED=0
    TASK_NUM=0
    FIRST_TASK=true

    while IFS= read -r task_id; do
        [ -n "$task_id" ] || continue
        TASK_NUM=$((TASK_NUM + 1))

        echo ""
        log_info "[$TASK_NUM/$TASK_COUNT] Processing $task_id"
        echo ""

        # Push Griddly config if it exists
        push_griddly_config "$task_id"

        # Reset emulator between tasks (except for the first task)
        # Uses ADB userspace reboot (~10-15s) instead of container restart (~60s)
        if [ "$FIRST_TASK" = true ]; then
            FIRST_TASK=false
            log_info "First task - emulator already fresh"
        else
            log_info "Resetting emulator for next task..."
            if ! reset_emulator; then
                log_error "Failed to reset emulator for $task_id"
                FAILED=$((FAILED + 1))
                continue
            fi
        fi

        # Run the task
        if run_task "$task_id"; then
            PASSED=$((PASSED + 1))
        else
            FAILED=$((FAILED + 1))
        fi

        # Brief pause between tasks
        sleep 2
    done <<< "$TASK_LIST"

    # Summary
    echo ""
    echo "============================================================"
    echo "                    SUMMARY"
    echo "============================================================"
    echo ""
    log_info "Total tasks: $TASK_COUNT"
    log_success "Passed: $PASSED"
    if [ $FAILED -gt 0 ]; then
        log_error "Failed: $FAILED"
    else
        log_info "Failed: $FAILED"
    fi
    echo ""

    # Show output summary if exists
    if [ -f output/summary.json ]; then
        log_info "Results saved to output/"
        echo ""
        cat output/summary.json | python3 -c "
import sys, json
data = json.load(sys.stdin)
summary = data.get('summary', {})
print(f\"  Resolve Rate: {summary.get('resolve_rate', 0)*100:.1f}%\")
print(f\"  Total Instances: {summary.get('total_instances', 0)}\")
print(f\"  Resolved: {summary.get('resolved_instances', 0)}\")
" 2>/dev/null || true
    fi

    echo ""
    log_info "Evaluation complete!"

    # Exit with appropriate code
    if [ $FAILED -gt 0 ]; then
        exit 1
    fi
    exit 0
}

# Run main
main
