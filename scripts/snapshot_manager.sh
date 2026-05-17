#!/bin/bash
# Emulator snapshot import/export utility
#
# Manages Android emulator snapshots for W8-RL training runs.
# Snapshots are stored in the emulator's AVD directory and can be
# exported as compressed tar.gz files for sharing or backup.
#
# Usage:
#   ./scripts/snapshot_manager.sh export <name> <output.tar.gz>
#   ./scripts/snapshot_manager.sh import <input.tar.gz> [name]
#   ./scripts/snapshot_manager.sh list
#   ./scripts/snapshot_manager.sh validate <name>
#
# Examples:
#   # Export current snapshot for sharing
#   ./scripts/snapshot_manager.sh export w8rl_golden ./my_snapshot.tar.gz
#
#   # Import a snapshot from a file
#   ./scripts/snapshot_manager.sh import ./my_snapshot.tar.gz
#
#   # Import with a different name
#   ./scripts/snapshot_manager.sh import ./my_snapshot.tar.gz imported_snapshot
#
#   # List all available snapshots
#   ./scripts/snapshot_manager.sh list
#
#   # Validate a snapshot is not corrupt
#   ./scripts/snapshot_manager.sh validate w8rl_golden

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

CONTAINER="${ANDROID_CONTAINER:-griddly-android-world}"
AVD_NAME="${EMULATOR_NAME:-Pixel_6_API_34}"
SNAPSHOT_BASE="/root/.android/avd/${AVD_NAME}.avd/snapshots"
COMPOSE_FILE="docker-compose.ray.yml"
PROFILE="standalone"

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

# Check if container is running
check_container() {
    if ! docker ps --filter "name=${CONTAINER}" --filter "status=running" | grep -q "${CONTAINER}"; then
        log_error "Container '${CONTAINER}' is not running"
        log_info "Start it with: docker compose -f ${COMPOSE_FILE} --profile ${PROFILE} up -d ${CONTAINER}"
        exit 1
    fi
}

# Validate a snapshot has all required files and is not corrupt
validate_snapshot_internal() {
    local name="$1"
    local snapshot_dir="${SNAPSHOT_BASE}/${name}"
    local valid=true

    log_info "Validating snapshot '${name}'..."

    for file in ram.bin snapshot.pb hardware.ini; do
        if docker exec "$CONTAINER" test -f "${snapshot_dir}/${file}"; then
            local size
            size=$(docker exec "$CONTAINER" stat -c%s "${snapshot_dir}/${file}")
            echo -e "  ${GREEN}✓${NC} ${file}: ${size} bytes"
        else
            echo -e "  ${RED}✗${NC} ${file}: MISSING"
            valid=false
        fi
    done

    # Check ram.bin size (must be >= 1MB)
    if docker exec "$CONTAINER" test -f "${snapshot_dir}/ram.bin"; then
        local ram_size
        ram_size=$(docker exec "$CONTAINER" stat -c%s "${snapshot_dir}/ram.bin")
        if [ "$ram_size" -lt 1000000 ]; then
            echo -e "  ${RED}✗${NC} ram.bin too small (${ram_size} bytes, expected >= 1MB)"
            valid=false
        fi
    fi

    if [ "$valid" = true ]; then
        log_success "Snapshot validation passed"
        return 0
    else
        log_error "Snapshot validation failed"
        return 1
    fi
}

# Export a snapshot to a tar.gz file
cmd_export() {
    local name="${1:?Usage: $0 export <name> <output.tar.gz>}"
    local output="${2:?Usage: $0 export <name> <output.tar.gz>}"

    check_container

    # Validate snapshot exists
    if ! docker exec "$CONTAINER" test -d "${SNAPSHOT_BASE}/${name}"; then
        log_error "Snapshot '${name}' does not exist"
        exit 1
    fi

    log_info "Exporting snapshot '${name}' to ${output}..."

    # Validate before export
    if ! validate_snapshot_internal "$name"; then
        log_error "Cannot export invalid snapshot"
        exit 1
    fi

    # Create tar.gz from snapshot directory
    docker exec "$CONTAINER" tar -czf - -C "$SNAPSHOT_BASE" "$name" > "$output"

    local size
    size=$(ls -lh "$output" | awk '{print $5}')
    log_success "Exported: ${output} (${size})"
}

# Import a snapshot from a tar.gz file
cmd_import() {
    local input="${1:?Usage: $0 import <input.tar.gz> [name]}"

    # Extract original name from tar
    local original_name
    original_name=$(tar -tzf "$input" 2>/dev/null | head -1 | cut -d'/' -f1)

    local name="${2:-$original_name}"

    if [ -z "$name" ]; then
        log_error "Could not determine snapshot name from archive"
        exit 1
    fi

    check_container

    log_info "Importing snapshot from ${input} as '${name}'..."

    # Ensure snapshot directory exists
    docker exec "$CONTAINER" mkdir -p "$SNAPSHOT_BASE"

    # Remove existing snapshot if present
    if docker exec "$CONTAINER" test -d "${SNAPSHOT_BASE}/${name}"; then
        log_warn "Removing existing snapshot '${name}'..."
        docker exec "$CONTAINER" rm -rf "${SNAPSHOT_BASE}/${name}"
    fi

    # Extract snapshot into container
    # Use a subshell to avoid SIGPIPE issues with large files
    log_info "Extracting archive (this may take a moment for large snapshots)..."
    if ! (cat "$input" | docker exec -i "$CONTAINER" tar -xzf - -C "$SNAPSHOT_BASE"); then
        # Check if files were actually extracted despite exit code
        if ! docker exec "$CONTAINER" test -d "${SNAPSHOT_BASE}/${original_name}"; then
            log_error "Failed to extract snapshot archive"
            exit 1
        fi
    fi

    # If renaming, move the extracted directory
    if [ "$name" != "$original_name" ]; then
        docker exec "$CONTAINER" mv "${SNAPSHOT_BASE}/${original_name}" "${SNAPSHOT_BASE}/${name}"
    fi

    # Validate after import
    if validate_snapshot_internal "$name"; then
        log_success "Import completed successfully"
        docker exec "$CONTAINER" ls -lh "${SNAPSHOT_BASE}/${name}/"
    else
        log_error "Import failed - snapshot validation failed"
        exit 1
    fi
}

# List all snapshots
cmd_list() {
    check_container

    log_info "Available snapshots in ${CONTAINER}:"
    echo ""

    if docker exec "$CONTAINER" test -d "$SNAPSHOT_BASE"; then
        docker exec "$CONTAINER" ls -la "$SNAPSHOT_BASE" 2>/dev/null | tail -n +2 || echo "  (none)"

        echo ""
        log_info "Snapshot details:"
        for snapshot in $(docker exec "$CONTAINER" ls "$SNAPSHOT_BASE" 2>/dev/null); do
            local snapshot_dir="${SNAPSHOT_BASE}/${snapshot}"
            if docker exec "$CONTAINER" test -d "$snapshot_dir"; then
                local ram_size
                ram_size=$(docker exec "$CONTAINER" stat -c%s "${snapshot_dir}/ram.bin" 2>/dev/null || echo "0")
                local ram_mb=$((ram_size / 1024 / 1024))
                echo "  ${snapshot}: ${ram_mb}MB RAM"
            fi
        done
    else
        echo "  No snapshots found (snapshot directory does not exist)"
    fi
}

# Validate a snapshot
cmd_validate() {
    local name="${1:?Usage: $0 validate <name>}"

    check_container

    if ! docker exec "$CONTAINER" test -d "${SNAPSHOT_BASE}/${name}"; then
        log_error "Snapshot '${name}' does not exist"
        exit 1
    fi

    validate_snapshot_internal "$name"
}

# Show usage
usage() {
    echo "Usage: $0 {export|import|list|validate} [args...]"
    echo ""
    echo "Commands:"
    echo "  export <name> <output.tar.gz>  Export a snapshot to a file"
    echo "  import <input.tar.gz> [name]   Import a snapshot from a file"
    echo "  list                           List all available snapshots"
    echo "  validate <name>                Validate a snapshot is not corrupt"
    echo ""
    echo "Examples:"
    echo "  $0 export w8rl_golden ./my_snapshot.tar.gz"
    echo "  $0 import ./my_snapshot.tar.gz"
    echo "  $0 import ./my_snapshot.tar.gz custom_name"
    echo "  $0 list"
    echo "  $0 validate w8rl_golden"
}

# Main command dispatch
case "${1:-}" in
    export)
        shift
        cmd_export "$@"
        ;;
    import)
        shift
        cmd_import "$@"
        ;;
    list)
        cmd_list
        ;;
    validate)
        shift
        cmd_validate "$@"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        usage
        exit 1
        ;;
esac
