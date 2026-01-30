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
snapshot_enable="${EMULATOR_SNAPSHOT_ENABLE:-1}"
snapshot_name="${EMULATOR_SNAPSHOT_NAME:-w8rl_clean}"
snapshot_after_install="${EMULATOR_SNAPSHOT_AFTER_INSTALL:-1}"
snapshot_wait_timeout="${EMULATOR_SNAPSHOT_WAIT_TIMEOUT:-300}"
rehydrate_enable="${EMULATOR_REHYDRATE_AVD:-1}"
wipe_data="${EMULATOR_WIPE_DATA:-0}"
avd_home="${ANDROID_AVD_HOME:-$HOME/.android/avd}"
avd_dir="${avd_home}/${emulator_name}.avd"

rehydrate_avd() {
    if [ "$rehydrate_enable" -ne 1 ]; then
        return 0
    fi

    if [ -f "${avd_home}/${emulator_name}.ini" ]; then
        return 0
    fi

    if [ -d "/opt/avd-base" ]; then
        echo "Rehydrating AVD definition into ${avd_home}"
        mkdir -p "${avd_home}"
        cp -a /opt/avd-base/. "${avd_home}/"
    fi
}

# 1. Launch Emulator
echo "Launching Emulator ($emulator_name)..."
# Ensure the AVD definition exists even when snapshots are on a volume.
rehydrate_avd

if [ "$rehydrate_enable" -ne 1 ] && [ ! -f "${avd_home}/${emulator_name}.ini" ]; then
    echo "AVD definition missing and rehydration disabled. Enable EMULATOR_REHYDRATE_AVD or seed ${avd_home}."
    exit 1
fi

# Safe kill of any prior emulator sessions without tripping -e/pipefail.
adb devices | awk '/emulator/{print $1}' | while read -r emu_id; do
    [ -n "$emu_id" ] && adb -s "$emu_id" emu kill || true
done

snapshot_flags="-no-snapshot-save -no-snapshot-load"
if [ "$snapshot_enable" -eq 1 ]; then
    if [ -d "${avd_dir}/snapshots/${snapshot_name}" ]; then
        echo "Using snapshot ${snapshot_name} from ${avd_dir}"
        snapshot_flags="-snapshot ${snapshot_name} -no-snapshot-save"
    else
        echo "Snapshot ${snapshot_name} not found; cold boot with save enabled"
        snapshot_flags="-no-snapshot-load"
    fi
fi

wipe_flags=""
if [ "$wipe_data" -eq 1 ]; then
    echo "Cold boot enabled: wiping emulator data"
    wipe_flags="-wipe-data"
fi

options="@${emulator_name} -no-boot-anim -memory 2048 ${hw_accel_flag} -grpc 8554 ${snapshot_flags} ${wipe_flags} ${fast_flags} ${extra_flags}"

if [ "$WEB_VNC" == "true" ]; then
    echo "WEB_VNC enabled: Running with window and GPU"
    # -gpu swiftshader_indirect is reliable for headless/container environments
    options="$options -gpu swiftshader_indirect"
else
    echo "WEB_VNC disabled: Running headless"
    options="$options -no-window -gpu off"
fi

emulator $options &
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

save_snapshot() {
    if [ "$snapshot_enable" -ne 1 ]; then
        return 0
    fi

    if [ -d "${avd_dir}/snapshots/${snapshot_name}" ]; then
        return 0
    fi

    local waited=0
    if [ "$snapshot_after_install" -eq 1 ]; then
        while [ ! -f "/tmp/install-apks-done" ] && [ $waited -lt "$snapshot_wait_timeout" ]; do
            if [ -f "/tmp/install-apks-failed" ]; then
                echo "Snapshot skipped: APK install failed"
                return 0
            fi
            sleep 2
            waited=$((waited + 2))
        done
    fi

    local emu_serial
    emu_serial=$(adb devices | awk '/emulator/{print $1; exit}')
    if [ -z "$emu_serial" ]; then
        echo "Snapshot skipped: no emulator serial found"
        return 0
    fi

    echo "Saving snapshot ${snapshot_name} (serial: ${emu_serial})"
    adb -s "$emu_serial" emu avd snapshot save "$snapshot_name" 2>/dev/null || \
        echo "Snapshot save failed (continuing)"
}

save_snapshot &
SNAPSHOT_PID=$!

# Cleanup function to kill background jobs on exit
cleanup_on_exit() {
    if [ -n "$SNAPSHOT_PID" ] && kill -0 "$SNAPSHOT_PID" 2>/dev/null; then
        echo "Cleaning up snapshot job (PID $SNAPSHOT_PID)..."
        kill "$SNAPSHOT_PID" 2>/dev/null || true
    fi
}
trap cleanup_on_exit EXIT

# NOTE: CDP setup (browser launch, adb forward, socat bridge) is now handled
# by the cdp-bridge s6 service to ensure proper sequencing and health checks.

echo "Emulator Setup Complete. Keeping process alive..."
wait $EMULATOR_PID
