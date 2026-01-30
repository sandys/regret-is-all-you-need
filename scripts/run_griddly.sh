#!/bin/bash
#
# Run Griddly task in rollout-openenv.
#
# Usage:
#   ./scripts/run_griddly.sh
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Configuration
COMPOSE_FILE="docker-compose.ray.yml"
PROFILE="standalone"
EMULATOR_HEALTH_TIMEOUT=400

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[OK]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

# 1. Start Emulator if not running
start_emulator() {
    log_info "Checking Android emulator..."
    
    # Check if healthy
    local status=$(docker inspect --format='{{.State.Health.Status}}' android-world 2>/dev/null || echo "not_found")
    if [ "$status" = "healthy" ]; then
        log_success "Emulator already running and healthy"
        return 0
    fi

    log_info "Starting emulator (this may take a minute)..."
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" up -d android-world

    # Wait for healthy
    local elapsed=0
    while [ $elapsed -lt $EMULATOR_HEALTH_TIMEOUT ]; do
        status=$(docker inspect --format='{{.State.Health.Status}}' android-world 2>/dev/null || echo "not_found")
        if [ "$status" = "healthy" ]; then
            log_success "Emulator is now healthy"
            return 0
        fi
        echo -n "."
        sleep 5
        elapsed=$((elapsed + 5))
    done
    
    log_error "Emulator failed to become healthy"
    return 1
}

# 2. Run Task
run_task() {
    log_info "Running Griddly task..."
    
    # Ensure ray-worker is built (fast if already built)
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" build ray-worker > /dev/null

    # Run the script inside ray-worker
    # We mount the local directory to ensure latest scripts are used
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" run --rm \
        --user root \
        -e PYTHONPATH=/home/ray/app \
        ray-worker \
        python3 scripts/play_griddly.py
}

# Main
main() {
    if start_emulator; then
        run_task
    else
        exit 1
    fi
}

main
