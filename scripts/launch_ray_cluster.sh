#!/bin/bash
# launch_ray_cluster.sh - Launch Ray cluster for SkyRL training
#
# Usage:
#   ./scripts/launch_ray_cluster.sh start       # Start cluster
#   ./scripts/launch_ray_cluster.sh stop        # Stop cluster
#   ./scripts/launch_ray_cluster.sh status      # Check status
#   ./scripts/launch_ray_cluster.sh logs        # View logs
#   ./scripts/launch_ray_cluster.sh shell       # Shell into ray-head

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

COMPOSE_FILE="docker-compose.ray.yml"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_prerequisites() {
    # Check Docker
    if ! command -v docker &> /dev/null; then
        print_error "Docker not found. Please install Docker."
        exit 1
    fi

    # Check Docker Compose
    if ! docker compose version &> /dev/null; then
        print_error "Docker Compose not found. Please install Docker Compose v2."
        exit 1
    fi

    # Check KVM for Android emulator
    if [[ ! -e /dev/kvm ]]; then
        print_warning "/dev/kvm not found. Android emulator will run slowly without KVM."
    fi

    # Check WootzApp APK
    if [[ ! -f "android_world/docker_setup/apks/WootzApp-x86_64.apk" ]]; then
        print_warning "WootzApp APK not found. ChromiumRL signals may not work."
    fi
}

start_cluster() {
    print_status "Starting Ray cluster..."

    check_prerequisites

    # Build images
    print_status "Building Docker images..."
    docker compose -f "$COMPOSE_FILE" build

    # Start services
    print_status "Starting services..."
    docker compose -f "$COMPOSE_FILE" up -d

    # Wait for Ray head to be healthy
    print_status "Waiting for Ray head to be ready..."
    local max_attempts=30
    local attempt=0
    while [[ $attempt -lt $max_attempts ]]; do
        if docker compose -f "$COMPOSE_FILE" exec -T ray-head ray status &> /dev/null; then
            print_status "Ray head is ready!"
            break
        fi
        ((attempt++))
        sleep 5
    done

    if [[ $attempt -eq $max_attempts ]]; then
        print_error "Ray head failed to start. Check logs with: $0 logs"
        exit 1
    fi

    # Wait for Android emulator
    print_status "Waiting for Android emulator (this may take 2-3 minutes)..."
    local max_attempts=60
    local attempt=0
    while [[ $attempt -lt $max_attempts ]]; do
        if curl -s http://localhost:9224/json/version &> /dev/null; then
            print_status "Android emulator is ready!"
            break
        fi
        ((attempt++))
        sleep 5
    done

    if [[ $attempt -eq $max_attempts ]]; then
        print_warning "Android emulator not responding. ChromiumRL may not work."
    fi

    print_status "Ray cluster is ready!"
    echo ""
    echo "Dashboard: http://localhost:8265"
    echo ""
    echo "To start training:"
    echo "  docker compose -f $COMPOSE_FILE exec ray-head python scripts/train_skyrl.py"
}

stop_cluster() {
    print_status "Stopping Ray cluster..."
    docker compose -f "$COMPOSE_FILE" down
    print_status "Cluster stopped."
}

show_status() {
    print_status "Cluster status:"
    docker compose -f "$COMPOSE_FILE" ps

    echo ""
    print_status "Ray status:"
    docker compose -f "$COMPOSE_FILE" exec -T ray-head ray status 2>/dev/null || echo "Ray head not running"
}

show_logs() {
    local service="${2:-}"
    if [[ -n "$service" ]]; then
        docker compose -f "$COMPOSE_FILE" logs -f "$service"
    else
        docker compose -f "$COMPOSE_FILE" logs -f
    fi
}

open_shell() {
    print_status "Opening shell in ray-head..."
    docker compose -f "$COMPOSE_FILE" exec ray-head bash
}

run_test() {
    local mode="${2:-mock}"
    local task="${3:-}"

    case "$mode" in
        mock)
            print_status "Running mock tests in Docker (no emulator needed)..."
            docker compose -f "$COMPOSE_FILE" run --rm --no-deps ray-head \
                python scripts/test_skyrl_env.py --mock
            ;;
        quick)
            print_status "Running quick validation in Docker..."
            # Just build and run tests without starting full cluster
            docker compose -f "$COMPOSE_FILE" build ray-head
            docker compose -f "$COMPOSE_FILE" run --rm --no-deps ray-head \
                python scripts/test_skyrl_env.py --mock
            ;;
        full)
            print_status "Running full tests with emulator..."
            # Ensure cluster is running
            if ! docker compose -f "$COMPOSE_FILE" ps ray-head 2>/dev/null | grep -q "running"; then
                print_warning "Cluster not running. Starting..."
                start_cluster
            fi
            # Run with specified task or default
            if [[ -n "$task" ]]; then
                docker compose -f "$COMPOSE_FILE" exec ray-head \
                    python scripts/test_skyrl_env.py --task "$task"
            else
                print_error "Full test requires --task <task_id>"
                print_status "Example: $0 test full django__django-10097"
                exit 1
            fi
            ;;
        *)
            print_error "Unknown test mode: $mode"
            echo "Usage: $0 test [mock|quick|full] [task_id]"
            exit 1
            ;;
    esac
}

validate_env() {
    print_status "Validating SkyRL environment in Docker..."

    # Build the image first
    print_status "Building ray-head image..."
    docker compose -f "$COMPOSE_FILE" build ray-head

    # Run validation
    print_status "Running environment validation..."
    docker compose -f "$COMPOSE_FILE" run --rm --no-deps ray-head \
        python -c "
from swe_rl.skyrl import (
    SWEBenchSkyRLEnv,
    flatten_reward,
    DEFAULT_REWARD_WEIGHTS,
    convert_swebench_to_parquet,
)
from swe_rl.skyrl.env import SWEBenchSkyRLEnv
from swe_rl.skyrl.reward import RewardWeights, flatten_reward, extract_reward_components
from swe_rl.skyrl.generator import SWEBenchGenerator, TrajectoryResult
from swe_rl.skyrl.data import SWEBENCH_PARQUET_SCHEMA
print('✓ All SkyRL imports successful')
print('✓ Environment ready for training')
"

    if [[ $? -eq 0 ]]; then
        print_status "Validation passed!"
    else
        print_error "Validation failed. Check error messages above."
        exit 1
    fi
}

prepare_data() {
    local input="${2:-}"
    local output="${3:-data/swebench_train.parquet}"

    if [[ -z "$input" ]]; then
        print_error "Input dataset required"
        echo "Usage: $0 prepare-data <input_dataset> [output_file]"
        echo "Example: $0 prepare-data princeton-nlp/SWE-bench_Verified data/swebench.parquet"
        exit 1
    fi

    print_status "Converting data to parquet format..."
    docker compose -f "$COMPOSE_FILE" run --rm --no-deps ray-head \
        python -m swe_rl.skyrl.data.parquet_converter \
            --input "$input" \
            --output "$output"
}

run_eval() {
    # Check cluster is running (look for "Up" in status)
    if ! docker compose -f "$COMPOSE_FILE" ps ray-head 2>/dev/null | grep -q "Up"; then
        print_error "Cluster not running. Start it first with: $0 start"
        exit 1
    fi

    shift 1 2>/dev/null || true

    print_status "Running eval with emulator..."
    docker compose -f "$COMPOSE_FILE" exec ray-head \
        python scripts/eval_skyrl.py "$@"
}

# Main
case "${1:-help}" in
    start)
        start_cluster
        ;;
    stop)
        stop_cluster
        ;;
    status)
        show_status
        ;;
    logs)
        show_logs "$@"
        ;;
    shell)
        open_shell
        ;;
    test)
        run_test "$@"
        ;;
    validate)
        validate_env
        ;;
    prepare-data)
        prepare_data "$@"
        ;;
    eval)
        run_eval "$@"
        ;;
    help|*)
        echo "Usage: $0 <command>"
        echo ""
        echo "Commands:"
        echo "  start        - Start Ray cluster with Android emulator"
        echo "  stop         - Stop Ray cluster and Android emulator"
        echo "  status       - Show cluster status"
        echo "  logs         - View logs (optionally: logs <service>)"
        echo "  shell        - Open shell in ray-head container"
        echo "  eval         - Run eval-only (no training) - requires cluster running"
        echo "  validate     - Validate SkyRL environment in Docker"
        echo "  prepare-data - Convert SWE-bench data to parquet"
        echo ""
        echo "Eval options:"
        echo "  $0 eval -n 10                  # Eval 10 instances"
        echo "  $0 eval --task django__django-10097  # Eval single task"
        echo "  $0 eval -o results.json        # Save results to file"
        echo ""
        echo "Example workflow:"
        echo "  $0 start                       # Start cluster with emulator"
        echo "  $0 eval -n 5                   # Eval 5 instances"
        echo "  $0 eval --task django__django-10097"
        echo "  $0 stop                        # Stop cluster and emulator"
        ;;
esac
