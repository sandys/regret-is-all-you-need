#!/bin/bash
# Create a clean emulator snapshot with WootzApp pre-installed and configured
#
# This script:
# 1. Starts the griddly-android-world container normally
# 2. Waits for full boot and APK installation
# 3. Disables unnecessary system apps
# 4. Saves a validated snapshot
#
# Usage:
#   ./scripts/create_golden_snapshot.sh [snapshot_name]
#
# The snapshot is saved inside the emulator's AVD directory (persisted via Docker volume).
# On subsequent boots, the emulator will automatically load this snapshot.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

SNAPSHOT_NAME="${1:-${EMULATOR_SNAPSHOT_NAME:-w8rl_golden}}"
CONTAINER_NAME="${ANDROID_CONTAINER:-griddly-android-world}"
SERVICE_NAME="${ANDROID_SERVICE:-griddly-android-world}"

echo "=== Creating Emulator Snapshot ==="
echo "Snapshot name: ${SNAPSHOT_NAME}"
echo "Container: ${CONTAINER_NAME}"
echo "Service: ${SERVICE_NAME}"

# Step 1: Ensure fresh build
echo ""
echo "Step 1: Building ${SERVICE_NAME} image..."
docker compose -f docker-compose.ray.yml --profile standalone build "$SERVICE_NAME"

# Step 2: Start container (wipe data for clean state)
echo ""
echo "Step 2: Starting ${SERVICE_NAME} with clean state..."
EMULATOR_WIPE_DATA=1 docker compose -f docker-compose.ray.yml --profile standalone up -d "$SERVICE_NAME"

# Step 3: Wait for full boot
echo ""
echo "Step 3: Waiting for emulator boot..."
timeout=300
elapsed=0
while [ $elapsed -lt $timeout ]; do
    boot_completed=$(docker exec $CONTAINER_NAME adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r' || echo "")
    if [ "$boot_completed" = "1" ]; then
        echo "Emulator boot complete after ${elapsed}s"
        break
    fi
    sleep 5
    elapsed=$((elapsed + 5))
    echo "  Waiting for boot... (${elapsed}s/${timeout}s)"
done

if [ "$boot_completed" != "1" ]; then
    echo "ERROR: Emulator did not boot within ${timeout}s"
    exit 1
fi

# Step 4: Wait for APK installation
echo ""
echo "Step 4: Waiting for APK installation..."
timeout=120
elapsed=0
while [ $elapsed -lt $timeout ]; do
    if docker exec $CONTAINER_NAME test -f /tmp/install-apks-done 2>/dev/null; then
        echo "APK installation complete after ${elapsed}s"
        break
    fi
    if docker exec $CONTAINER_NAME test -f /tmp/install-apks-failed 2>/dev/null; then
        echo "ERROR: APK installation failed"
        docker exec $CONTAINER_NAME cat /tmp/install-apks-failed 2>/dev/null || true
        exit 1
    fi
    sleep 5
    elapsed=$((elapsed + 5))
    echo "  Waiting for APK install... (${elapsed}s/${timeout}s)"
done

# Step 5: Disable unnecessary system apps (optional optimization)
echo ""
echo "Step 5: Disabling unnecessary system apps..."
docker exec $CONTAINER_NAME adb shell pm disable-user com.android.gallery3d 2>/dev/null || true
docker exec $CONTAINER_NAME adb shell pm disable-user com.android.music 2>/dev/null || true
docker exec $CONTAINER_NAME adb shell pm disable-user com.android.camera2 2>/dev/null || true
docker exec $CONTAINER_NAME adb shell pm disable-user com.android.contacts 2>/dev/null || true
docker exec $CONTAINER_NAME adb shell pm disable-user com.android.calendar 2>/dev/null || true
echo "  System apps disabled"

# Step 6: Save snapshot with validation
echo ""
echo "Step 6: Saving snapshot '${SNAPSHOT_NAME}'..."
emu_serial=$(docker exec $CONTAINER_NAME adb devices | awk '/emulator/{print $1; exit}')
if [ -z "$emu_serial" ]; then
    echo "ERROR: Could not find emulator serial"
    exit 1
fi
echo "  Emulator serial: ${emu_serial}"

# Save the snapshot
docker exec $CONTAINER_NAME adb -s "$emu_serial" emu avd snapshot save "$SNAPSHOT_NAME"
sleep 2  # Allow filesystem sync

# Validate the snapshot
echo "  Validating snapshot..."
AVD_NAME="${EMULATOR_NAME:-Pixel_6_API_34}"
SNAPSHOT_DIR="/root/.android/avd/${AVD_NAME}.avd/snapshots/${SNAPSHOT_NAME}"

validate_result=0
for file in ram.bin snapshot.pb hardware.ini; do
    if docker exec $CONTAINER_NAME test -f "${SNAPSHOT_DIR}/${file}"; then
        size=$(docker exec $CONTAINER_NAME stat -c%s "${SNAPSHOT_DIR}/${file}")
        echo "    ✓ ${file}: ${size} bytes"
    else
        echo "    ✗ ${file}: MISSING"
        validate_result=1
    fi
done

if [ $validate_result -ne 0 ]; then
    echo "ERROR: Snapshot validation failed"
    exit 1
fi

ram_size=$(docker exec $CONTAINER_NAME stat -c%s "${SNAPSHOT_DIR}/ram.bin")
if [ "$ram_size" -lt 1000000 ]; then
    echo "ERROR: ram.bin too small (${ram_size} bytes), snapshot is likely corrupt"
    exit 1
fi

echo "  Snapshot validated successfully"

# Step 7: Stop container gracefully
echo ""
echo "Step 7: Stopping container..."
docker compose -f docker-compose.ray.yml --profile standalone stop "$SERVICE_NAME"

# Summary
echo ""
echo "=== Snapshot Created Successfully ==="
echo ""
echo "Snapshot: ${SNAPSHOT_NAME}"
echo "Location: persisted in Docker volume (griddly-android-dot-android)"
echo ""
echo "On next container start, the emulator will automatically load this snapshot."
echo "Expected boot time: ~15-25s (vs ~90s cold boot)"
echo ""
echo "To export the snapshot for sharing:"
echo "  ./scripts/snapshot_manager.sh export ${SNAPSHOT_NAME} ./${SNAPSHOT_NAME}.tar.gz"
