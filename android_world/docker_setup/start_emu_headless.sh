#!/bin/bash

# Configuration
emulator_name=${EMULATOR_NAME}

source /app/docker_setup/adb_guard.sh
ensure_adb_ready

DEVICE_READY_MARKER="/tmp/adb-device-ready"
rm -f "$DEVICE_READY_MARKER"

function check_hardware_acceleration() {
    if [ -e /dev/kvm ]; then
        echo "-accel on"
    else
        echo "-accel off"
    fi
}

hw_accel_flag=$(check_hardware_acceleration)
fast_flags="-no-audio -no-metrics -netfast -camera-back none -camera-front none"
extra_flags="${EMULATOR_EXTRA_FLAGS:-}"

# 1. Launch Emulator
echo "Launching Emulator ($emulator_name)..."
# Safe kill of any prior emulator sessions without tripping -e/pipefail.
adb devices | awk '/emulator/{print $1}' | while read -r emu_id; do
    [ -n "$emu_id" ] && adb -s "$emu_id" emu kill || true
done

options="@${emulator_name} -no-window -no-snapshot-load -no-snapshot-save -no-boot-anim -memory 2048 ${hw_accel_flag} -grpc 8554 ${fast_flags} ${extra_flags}"

emulator $options -gpu off &
EMULATOR_PID=$!

echo "Emulator PID: $EMULATOR_PID"

# 2. Wait for Boot
echo "Waiting for boot..."
start_time=$(date +%s)
timeout=${EMULATOR_TIMEOUT:-300}

while true; do
    if ! kill -0 "$EMULATOR_PID" 2>/dev/null; then
        echo "Emulator process exited before boot completed"
        exit 1
    fi

    result=$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r' || true)
    
    if [ "$result" == "1" ]; then
        touch "$DEVICE_READY_MARKER"
        echo "Emulator boot complete - marker created (${DEVICE_READY_MARKER})"
        echo "Emulator is ready!"
        break
    fi

    if [ $(( $(date +%s) - start_time )) -ge "$timeout" ]; then
        echo "Emulator boot timeout after ${timeout}s"
        exit 1
    fi

    sleep 4
done

# 3. Setup Environment
echo "Disabling animations..."
adb shell "settings put global window_animation_scale 0.0"
adb shell "settings put global transition_animation_scale 0.0"
adb shell "settings put global animator_duration_scale 0.0"

# NOTE: CDP setup (browser launch, adb forward, socat bridge) is now handled
# by the cdp-bridge s6 service to ensure proper sequencing and health checks.

echo "Emulator Setup Complete. Keeping process alive..."
wait $EMULATOR_PID
