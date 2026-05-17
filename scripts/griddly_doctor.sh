#!/usr/bin/env bash
#
# Preflight checks for the Griddly/WootzApp runtime.
#
# This script does not build images or start containers. It verifies that the
# files, credentials, Docker setup, compose config, and optional CDP endpoint
# needed by the README flow are present.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

REQUIRE_OPENAI=0
REQUIRE_TINKER=0
CHECK_CDP=0
CDP_URL="http://localhost:${HOST_CDP_PORT:-9224}"

usage() {
    cat <<'EOF'
Usage: ./scripts/griddly_doctor.sh [options]

Options:
  --require-openai       Fail if OPENAI_API_KEY is missing.
  --require-tinker       Fail if TINKER_API_KEY is missing.
  --check-cdp            Verify a running WootzApp CDP endpoint.
  --cdp-url URL          CDP HTTP URL for --check-cdp.
                         Default: http://localhost:${HOST_CDP_PORT:-9224}
  -h, --help             Show this help.

Examples:
  ./scripts/griddly_doctor.sh
  ./scripts/griddly_doctor.sh --require-openai
  ./scripts/griddly_doctor.sh --check-cdp --cdp-url http://localhost:49224
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --require-openai)
            REQUIRE_OPENAI=1
            shift
            ;;
        --require-tinker)
            REQUIRE_TINKER=1
            shift
            ;;
        --check-cdp)
            CHECK_CDP=1
            shift
            ;;
        --cdp-url)
            CDP_URL="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $1"
            usage
            exit 2
            ;;
    esac
done

if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

ERRORS=0
WARNINGS=0

ok() {
    echo "[OK] $1"
}

warn() {
    WARNINGS=$((WARNINGS + 1))
    echo "[WARN] $1"
}

fail() {
    ERRORS=$((ERRORS + 1))
    echo "[ERROR] $1"
}

require_command() {
    local command_name="$1"
    if command -v "$command_name" >/dev/null 2>&1; then
        ok "$command_name found"
    else
        fail "$command_name not found"
    fi
}

check_file() {
    local path="$1"
    local label="$2"
    if [[ -s "$path" ]]; then
        ok "$label exists: $path"
    else
        fail "$label missing or empty: $path"
    fi
}

check_optional_file() {
    local path="$1"
    local label="$2"
    if [[ -s "$path" ]]; then
        ok "$label exists: $path"
    else
        warn "$label not found: $path"
    fi
}

check_env() {
    local name="$1"
    local required="$2"
    local value="${!name:-}"
    if [[ -n "$value" ]]; then
        ok "$name is set"
    elif [[ "$required" == "required" ]]; then
        fail "$name is not set"
    else
        warn "$name is not set"
    fi
}

echo "== Griddly runtime doctor =="
echo "Project: $PROJECT_DIR"
echo ""

echo "== Commands =="
require_command docker
require_command python3
require_command curl
if command -v docker >/dev/null 2>&1; then
    if docker compose version >/dev/null 2>&1; then
        ok "docker compose found"
    else
        fail "docker compose plugin not available"
    fi
    if docker info >/dev/null 2>&1; then
        ok "Docker daemon is reachable"
    else
        fail "Docker daemon is not reachable"
    fi
fi

echo ""
echo "== Required files =="
check_file "android_world/docker_setup/apks/WootzApp-x86_64.apk" "WootzApp x86_64 APK"
check_optional_file "android_world/docker_setup/apks/WootzApp.apk" "WootzApp generic APK copy"
check_file "secrets/gcp-service-account.json" "GCP service account JSON"
check_file ".env" ".env file"

if [[ -s "secrets/gcp-service-account.json" ]]; then
    if python3 - <<'PY' >/dev/null 2>&1
import json
with open("secrets/gcp-service-account.json") as f:
    data = json.load(f)
assert data.get("project_id")
PY
    then
        ok "GCP service account JSON parses and has project_id"
    else
        fail "GCP service account JSON is invalid or missing project_id"
    fi
fi

echo ""
echo "== Environment =="
check_env GOOGLE_APPLICATION_CREDENTIALS optional
check_env GCP_PROJECT_ID optional
check_env VERTEXAI_PROJECT optional
check_env VERTEXAI_LOCATION optional
if [[ -z "${GCP_PROJECT_ID:-}" && -z "${VERTEXAI_PROJECT:-}" ]]; then
    fail "Set either GCP_PROJECT_ID or VERTEXAI_PROJECT"
fi
if [[ "$REQUIRE_OPENAI" == "1" ]]; then
    check_env OPENAI_API_KEY required
else
    check_env OPENAI_API_KEY optional
fi
if [[ "$REQUIRE_TINKER" == "1" ]]; then
    check_env TINKER_API_KEY required
else
    check_env TINKER_API_KEY optional
fi

if [[ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" ]]; then
    if [[ -s "$GOOGLE_APPLICATION_CREDENTIALS" ]]; then
        ok "GOOGLE_APPLICATION_CREDENTIALS points to an existing file"
    else
        warn "GOOGLE_APPLICATION_CREDENTIALS does not point to a readable file: $GOOGLE_APPLICATION_CREDENTIALS"
    fi
fi

echo ""
echo "== Compose config =="
if docker compose -f docker-compose.ray.yml --profile standalone config --quiet >/dev/null 2>&1; then
    ok "docker-compose.ray.yml renders for profile standalone"
else
    fail "docker-compose.ray.yml failed validation"
fi

if [[ "$CHECK_CDP" == "1" ]]; then
    echo ""
    echo "== CDP endpoint =="
    if response="$(curl -fsS "${CDP_URL%/}/json/version" 2>/dev/null)"; then
        ok "CDP responds at ${CDP_URL%/}/json/version"
        if echo "$response" | grep -q "com.wootzapp.web"; then
            ok "CDP reports WootzApp package"
        else
            warn "CDP response did not include Android-Package com.wootzapp.web"
        fi
        if echo "$response" | grep -q "Chrome/127"; then
            ok "CDP reports expected Chrome/127 WootzApp build"
        else
            warn "CDP response did not include Chrome/127"
        fi
    else
        fail "CDP did not respond at ${CDP_URL%/}/json/version"
    fi
fi

echo ""
echo "== Result =="
if [[ "$ERRORS" -gt 0 ]]; then
    echo "[FAIL] $ERRORS error(s), $WARNINGS warning(s)"
    exit 1
fi

echo "[OK] preflight passed with $WARNINGS warning(s)"
