#!/usr/bin/env bash
set -euo pipefail

INSTANCE_ID="${1:-design2code_0000}"
shift || true

# Detect Docker socket GID dynamically (varies by system: 118, 998, 999, etc.)
if [ -S /var/run/docker.sock ]; then
    export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
else
    export DOCKER_GID=998  # fallback
fi

docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-ray-head griddly-android-world

OPENENV_PORT="${OPENENV_PORT:-8000}"
OPENENV_HEALTH_URL="${OPENENV_HEALTH_URL:-http://127.0.0.1:${OPENENV_PORT}}"
BASE_URL_ARG=(--base-url "http://griddly-ray-head:8000")
if [ -n "${OPENENV_BASE_URL:-}" ]; then
  BASE_URL_ARG=(--base-url "${OPENENV_BASE_URL}")
fi

start_openenv_server() {
  docker compose -f docker-compose.ray.yml --profile standalone exec -T \
    -e OPENENV_PORT="${OPENENV_PORT}" \
    -e W8RL_TASK_TYPE=design2code \
    -e W8RL_INSTANCE_ID="${INSTANCE_ID}" \
    -e W8RL_CDP_URL=http://griddly-android-world:9224 \
    -e W8RL_ADB_HOST=griddly-android-world:5555 \
    griddly-ray-head \
    bash -lc "nohup python -c \"from ray import serve; import os, time; from w8_rl.openenv.serve_app import OpenEnvDeployment; port=int(os.getenv('OPENENV_PORT','8000')); serve.start(http_options={'host':'0.0.0.0','port':port}); serve.run(OpenEnvDeployment.bind(cdp_url=os.getenv('W8RL_CDP_URL'), adb_host=os.getenv('W8RL_ADB_HOST')), route_prefix='/'); time.sleep(1e9)\" >/tmp/openenv_serve.log 2>&1 &"
}

wait_for_ray_head() {
  local timeout="${1:-120}"
  local start
  start="$(date +%s)"
  while true; do
    if docker compose -f docker-compose.ray.yml exec -T griddly-ray-head ray status 2>/dev/null | grep -q "Node status"; then
      return 0
    fi
    if [ $(( $(date +%s) - start )) -ge "$timeout" ]; then
      echo "Ray head did not become ready within ${timeout}s" >&2
      exit 1
    fi
    sleep 5
  done
}

wait_for_cdp() {
  local timeout="${1:-180}"
  local start
  start="$(date +%s)"
  while true; do
    if curl -fs "http://localhost:${HOST_CDP_PORT:-9224}/json/version" >/dev/null 2>&1; then
      return 0
    fi
    if [ $(( $(date +%s) - start )) -ge "$timeout" ]; then
      echo "CDP did not become ready within ${timeout}s" >&2
      exit 1
    fi
    sleep 5
  done
}

wait_for_ray_head 120
wait_for_cdp 180

# Start Ray Serve OpenEnv server on griddly-ray-head if not already running.
if ! docker compose -f docker-compose.ray.yml exec -T \
  -e OPENENV_HEALTH_URL="${OPENENV_HEALTH_URL}" \
  griddly-ray-head \
  python - <<'PY'
import json,sys,os
import requests
try:
    base_url = os.environ.get("OPENENV_HEALTH_URL")
    if not base_url:
        sys.exit(1)
    r = requests.get(f"{base_url}/health", timeout=1)
    if r.status_code == 200:
        data = r.json()
        if data.get('backend') == 'ray_serve':
            sys.exit(0)
except Exception:
    pass
sys.exit(1)
PY
then
  start_openenv_server &
  sleep 2
fi

docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  -e RAY_ADDRESS="${RAY_ADDRESS:-ray://griddly-ray-head:10001}" \
  -e W8RL_TASK_TYPE=design2code \
  -e W8RL_INSTANCE_ID="${INSTANCE_ID}" \
  -e W8RL_CDP_URL=http://griddly-android-world:9224 \
  -e W8RL_ADB_HOST=griddly-android-world:5555 \
  griddly-ray-worker \
  python scripts/run_design2code_openenv.py --no-start-server "${BASE_URL_ARG[@]}" --instance-id "${INSTANCE_ID}" "$@"
