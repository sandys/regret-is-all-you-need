#!/bin/bash

# Configuration
emulator_name=${EMULATOR_NAME}

function check_hardware_acceleration() {
    echo "-accel on"
}

hw_accel_flag=$(check_hardware_acceleration)

# 1. Launch Emulator
echo "Launching Emulator ($emulator_name)..."
adb devices | grep emulator | cut -f1 | xargs -I {} adb -s "{}" emu kill

options="@${emulator_name} -no-window -no-snapshot -no-boot-anim -memory 2048 ${hw_accel_flag} -grpc 8554"

emulator $options -gpu off &
EMULATOR_PID=$!

echo "Emulator PID: $EMULATOR_PID"

# 2. Wait for Boot
echo "Waiting for boot..."
start_time=$(date +%s)
timeout=${EMULATOR_TIMEOUT:-300}

while true; do
    result=$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')
    
    if [ "$result" == "1" ]; then
        echo "Emulator is ready!"
        break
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
