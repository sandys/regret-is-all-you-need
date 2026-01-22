#!/usr/bin/env bash
set -euo pipefail

INSTANCE_ID="${1:-design2code_0000}"
shift || true

docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world

wait_for_cdp() {
  local timeout="${1:-180}"
  local start
  start="$(date +%s)"
  while true; do
    if curl -fs http://localhost:9224/json/version >/dev/null 2>&1; then
      return 0
    fi
    if [ $(( $(date +%s) - start )) -ge "$timeout" ]; then
      echo "CDP did not become ready within ${timeout}s" >&2
      exit 1
    fi
    sleep 5
  done
}

wait_for_cdp 180

docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  -e W8RL_TASK_TYPE=design2code \
  -e W8RL_INSTANCE_ID="${INSTANCE_ID}" \
  ray-worker \
  python scripts/run_design2code_openenv.py --instance-id "${INSTANCE_ID}" "$@"
