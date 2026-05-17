#!/usr/bin/env bash
#
# Start, stop, and inspect the standalone Griddly runtime.
#
# This is a convenience wrapper around docker compose for operators who want the
# Android/WootzApp CDP runtime without launching a full eval/training command.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

COMPOSE_FILE="docker-compose.ray.yml"
PROFILE="standalone"

export HOST_CDP_PORT="${HOST_CDP_PORT:-9224}"
export HOST_APPIUM_PORT="${HOST_APPIUM_PORT:-4723}"
export HOST_ANDROID_CONSOLE_PORT="${HOST_ANDROID_CONSOLE_PORT:-5554}"
export HOST_ANDROID_ADB_PORT="${HOST_ANDROID_ADB_PORT:-5555}"
export HOST_VNC_PORT="${HOST_VNC_PORT:-6080}"
export HOST_RAY_GCS_PORT="${HOST_RAY_GCS_PORT:-6379}"
export HOST_RAY_CLIENT_PORT="${HOST_RAY_CLIENT_PORT:-10001}"
export HOST_RAY_DASHBOARD_PORT="${HOST_RAY_DASHBOARD_PORT:-8265}"

usage() {
    cat <<EOF
Usage: ./scripts/griddly_runtime.sh <command>

Commands:
  start       Start griddly-ray-head and griddly-android-world.
  stop        Stop and remove the standalone runtime containers.
  restart     Stop, then start.
  status      Show compose status and CDP identity if reachable.
  logs        Tail Android and Ray logs.
  doctor      Run preflight checks against the configured CDP port.
  help        Show this help.

Common port override:
  HOST_CDP_PORT=49224 HOST_VNC_PORT=6081 HOST_RAY_DASHBOARD_PORT=8275 ./scripts/griddly_runtime.sh start

Visible URLs:
  noVNC:         http://localhost:${HOST_VNC_PORT}
  CDP version:   http://localhost:${HOST_CDP_PORT}/json/version
  Ray dashboard: http://localhost:${HOST_RAY_DASHBOARD_PORT}
EOF
}

check_docker() {
    if ! command -v docker >/dev/null 2>&1; then
        echo "[ERROR] docker is not installed or not on PATH"
        exit 1
    fi
    if ! docker info >/dev/null 2>&1; then
        cat <<'EOF'
[ERROR] Docker daemon is not reachable.

Start it with one of:
  sudo systemctl start docker
  sudo service docker start

If you use Docker Desktop, start Docker Desktop and rerun this command.
EOF
        exit 1
    fi
}

load_env() {
    if [[ -f .env ]]; then
        set -a
        # shellcheck disable=SC1091
        . ./.env
        set +a
    fi
}

start_runtime() {
    check_docker
    load_env
    export WEB_VNC="${WEB_VNC:-true}"
    echo "[INFO] Starting Griddly runtime..."
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" up -d --force-recreate \
        griddly-ray-head griddly-android-world
    echo "[OK] Runtime started"
    echo "[INFO] noVNC: http://localhost:${HOST_VNC_PORT}"
    echo "[INFO] CDP: http://localhost:${HOST_CDP_PORT}/json/version"
    echo "[INFO] Ray dashboard: http://localhost:${HOST_RAY_DASHBOARD_PORT}"
}

stop_runtime() {
    check_docker
    echo "[INFO] Stopping Griddly runtime..."
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" down --remove-orphans
    echo "[OK] Runtime stopped"
}

status_runtime() {
    check_docker
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" ps
    echo ""
    echo "[INFO] Checking CDP at http://localhost:${HOST_CDP_PORT}/json/version"
    if curl -fsS "http://localhost:${HOST_CDP_PORT}/json/version" | python3 -m json.tool; then
        echo "[OK] CDP reachable"
    else
        echo "[WARN] CDP not reachable"
    fi
}

logs_runtime() {
    check_docker
    docker compose -f "$COMPOSE_FILE" --profile "$PROFILE" logs -f \
        griddly-android-world griddly-ray-head
}

doctor_runtime() {
    "$SCRIPT_DIR/griddly_doctor.sh" --check-cdp --cdp-url "http://localhost:${HOST_CDP_PORT}"
}

command="${1:-help}"
case "$command" in
    start)
        start_runtime
        ;;
    stop)
        stop_runtime
        ;;
    restart)
        stop_runtime
        start_runtime
        ;;
    status)
        status_runtime
        ;;
    logs)
        logs_runtime
        ;;
    doctor)
        doctor_runtime
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "[ERROR] Unknown command: $command"
        usage
        exit 2
        ;;
esac
