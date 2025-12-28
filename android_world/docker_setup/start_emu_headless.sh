#!/bin/bash

# Configuration
emulator_name=${EMULATOR_NAME}

function check_hardware_acceleration() {
    echo "-accel on" # Assume on for KVM
}

hw_accel_flag=$(check_hardware_acceleration)

# 1. Launch Emulator in BACKGROUND
echo "Launching Emulator ($emulator_name)..."
adb devices | grep emulator | cut -f1 | xargs -I {} adb -s "{}" emu kill

options="@${emulator_name} -no-window -no-snapshot -no-boot-anim -memory 2048 ${hw_accel_flag} -grpc 8554"

# Assuming Linux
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

echo "Enabling remote debugging..."
adb shell "echo '_ --remote-debugging-port=9222' > /data/local/tmp/chrome-command-line"
adb shell "chmod 0777 /data/local/tmp/chrome-command-line"

# 4. Launch Browser (CRITICAL for CDP Socket)
echo "Launching Browser..."
adb shell am start -a android.intent.action.VIEW -d "about:blank"
sleep 5

# 5. Network Forwarding
echo "Setting up network forwarding..."

# Forward ADB (5555)
nohup socat tcp-listen:5555,bind=0.0.0.0,fork tcp:127.0.0.1:5555 >/dev/null 2>&1 &

# Forward CDP (9222)
# Map Device:AbstractSocket -> Container:127.0.0.1:9222
adb forward tcp:9222 localabstract:chrome_devtools_remote
# Proxy Container:0.0.0.0:9222 -> Container:127.0.0.1:9222
nohup socat tcp-listen:9222,bind=0.0.0.0,fork tcp:127.0.0.1:9222 >/dev/null 2>&1 &

echo "Environment Ready. Keeping container alive..."
wait $EMULATOR_PID
