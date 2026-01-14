#!/bin/bash
#
# Run all SWE-bench tasks with full Docker-based flow.
#
# This script:
# 1. Verifies prerequisites (secrets, Docker, etc.)
# 2. Builds the ray-worker container (with smart cache invalidation)
# 3. For each task:
#    a. Starts fresh Android emulator
#    b. Waits for healthy
#    c. Runs the task in ray-worker container
#    d. Stops Android emulator
# 4. Cleans up at the end
#
# Usage:
#   ./scripts/run_all_tasks.sh [--limit N] [--skip-visual] [--task TASK_ID] [--force-rebuild]
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Configuration
COMPOSE_FILE="docker-compose.ray.yml"
PROFILE="standalone"
EMULATOR_STARTUP_WAIT=120  # seconds to wait for emulator
EMULATOR_HEALTH_TIMEOUT=180  # max seconds to wait for healthy
SECRETS_FILE="secrets/gcp-service-account.json"

# Enable BuildKit for faster Docker builds
export DOCKER_BUILDKIT=1

# Detect Docker socket GID dynamically (varies by system: 118, 998, 999, etc.)
if [ -S /var/run/docker.sock ]; then
    export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
else
    export DOCKER_GID=998  # fallback
fi

# Parse arguments
LIMIT=""
SKIP_VISUAL=""
TASKS=""
FORCE_REBUILD=""
DESIGN2CODE_OFFICIAL=""
MODEL=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --limit)
            LIMIT="$2"
            shift 2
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
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--limit N] [--skip-visual] [--task TASK_ID] [--force-rebuild] [--design2code-official] [--model MODEL]"
            exit 1
            ;;
    esac
done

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

# Build ray-worker - Docker handles layer caching automatically
# Code changes in swe_rl/ will invalidate only the relevant layers
build_ray_worker() {
    log_info "Building ray-worker container..."

    local build_args=""

    # Only use --no-cache if explicitly requested
    if [ -n "$FORCE_REBUILD" ]; then
        log_warn "Force rebuild requested (--force-rebuild) - this will rebuild ALL layers"
        build_args="--no-cache"
    fi

    # Docker automatically detects file changes and rebuilds affected layers
    # The Dockerfile is structured so swe_rl/ is copied late, allowing
    # base layers (apt-get, uv install) to be cached
    if ! docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" build $build_args ray-worker; then
        log_error "FATAL: Failed to build ray-worker container"
        exit 1
    fi

    log_success "ray-worker built"
}

# Verify the built container uses Gemini by instantiating the agent
# This catches configuration errors (missing credentials, wrong model) before task execution
verify_gemini_in_container() {
    log_info "Verifying Gemini configuration in container..."

    # Instantiate the agent to validate credentials and model configuration
    # This catches errors that a simple import would miss
    local model_check=$(docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm ray-worker \
        python3 -c "
from swe_rl.openhands.agent import OpenHandsAgent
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
    log_info "Cleaning up..."

    # Stop Android emulator
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" stop android-world 2>/dev/null || true
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f android-world 2>/dev/null || true

    # Remove any leftover task containers
    docker ps -a --filter "label=swe-rl.role=task" -q | xargs -r docker rm -f 2>/dev/null || true

    log_success "Cleanup complete"
}

# Trap for cleanup on exit
trap cleanup EXIT

# Start Android emulator and wait for healthy
start_emulator() {
    log_info "Starting Android emulator..."

    # Remove any existing container first
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f android-world 2>/dev/null || true

    # Start fresh
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" up -d android-world

    log_info "Waiting for emulator to start (${EMULATOR_STARTUP_WAIT}s initial wait)..."
    sleep 10  # Brief initial wait

    # Wait for healthy
    local elapsed=0
    local healthy=false

    while [ $elapsed -lt $EMULATOR_HEALTH_TIMEOUT ]; do
        local status=$(docker inspect --format='{{.State.Health.Status}}' android-world 2>/dev/null || echo "not_found")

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

        # Additional warmup for CDP
        log_info "Waiting for CDP endpoint..."
        sleep 10

        # Verify CDP is accessible AND it's WootzApp (not standard Chrome)
        local cdp_ok=false
        for i in {1..10}; do
            local browser_info=$(docker exec android-world curl -s http://localhost:9224/json/version 2>/dev/null)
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
            return 0
        else
            log_error "CDP endpoint not responding or wrong browser"
            log_error "Expected WootzApp (Chrome/127.x), check android-world container"
            return 1
        fi
    else
        log_error "Emulator did not become healthy within ${EMULATOR_HEALTH_TIMEOUT}s"
        docker logs android-world --tail 50
        return 1
    fi
}

# Stop Android emulator
stop_emulator() {
    log_info "Stopping Android emulator..."
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" stop android-world 2>/dev/null || true
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" rm -f android-world 2>/dev/null || true
    log_success "Emulator stopped"
}

# Run a single task
run_task() {
    local task_id="$1"

    log_info "============================================================"
    log_info "RUNNING TASK: $task_id"
    log_info "============================================================"

    # Run in ray-worker container
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm \
        --user root \
        -e DOCKER_BUILDKIT=1 \
        ray-worker \
        swe-rl execute --task "$task_id" $SKIP_VISUAL $DESIGN2CODE_OFFICIAL $MODEL --output /home/ray/app/output

    local exit_code=$?

    if [ $exit_code -eq 0 ]; then
        log_success "Task $task_id completed successfully"
    else
        log_error "Task $task_id failed with exit code $exit_code"
    fi

    return $exit_code
}

# Main execution
main() {
    echo ""
    echo "============================================================"
    echo "       SWE-RL FULL DOCKER EVALUATION"
    echo "============================================================"
    echo ""

    # Pre-flight checks
    log_info "Step 0: Pre-flight checks..."
    check_docker
    check_gemini_credentials
    echo ""

    # Step 1: Build ray-worker with smart cache invalidation
    log_info "Step 1: Building ray-worker container..."
    build_ray_worker

    # Step 1b: Verify Gemini is properly configured in container
    verify_gemini_in_container

    # Step 2: Get list of tasks
    log_info "Step 2: Getting list of tasks..."

    if [ -n "$TASKS" ]; then
        # Single task specified
        TASK_LIST="$TASKS"
    else
        # Get all task directories that have a Dockerfile
        TASK_LIST=$(find tasks/ -maxdepth 2 -name "Dockerfile" -exec dirname {} \; 2>/dev/null | xargs -I{} basename {} | head -n ${LIMIT:-999})
    fi

    if [ -z "$TASK_LIST" ]; then
        log_error "No tasks found in tasks/ directory"
        exit 1
    fi

    TASK_COUNT=$(echo "$TASK_LIST" | wc -l)
    log_success "Found $TASK_COUNT tasks to run"
    echo "$TASK_LIST" | while read t; do echo "  - $t"; done
    echo ""

    # Step 3: Run each task
    log_info "Step 3: Running tasks..."

    PASSED=0
    FAILED=0
    TASK_NUM=0

    for task_id in $TASK_LIST; do
        TASK_NUM=$((TASK_NUM + 1))

        echo ""
        log_info "[$TASK_NUM/$TASK_COUNT] Processing $task_id"
        echo ""

        # Start fresh emulator for this task
        if ! start_emulator; then
            log_error "Failed to start emulator for $task_id"
            FAILED=$((FAILED + 1))
            continue
        fi

        # Run the task
        if run_task "$task_id"; then
            PASSED=$((PASSED + 1))
        else
            FAILED=$((FAILED + 1))
        fi

        # Stop emulator before next task
        stop_emulator

        # Brief pause between tasks
        sleep 5
    done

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
