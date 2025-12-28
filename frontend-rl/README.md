# Frontend RL Environment

A fully containerized RL environment for training agents to fix visual bugs in frontend applications.

## Architecture

*   **Runner Container**: Orchestrates the workflow, runs the RL agent, and computes rewards.
*   **Android Container**: Runs the Android Emulator with Chromium.
*   **Task Container**: Ephemeral container hosting the specific task (e.g., Chart.js, Carbon).

## Usage

1.  Start the environment:
    ```bash
    cd deployment
    docker compose up -d
    ```

2.  Run the demo agent:
    ```bash
    docker exec frontend-rl-runner python3 run_demo.py
    ```

## Network Flow

1.  Runner spawns Task container (on shared `app_frontend-rl-net`).
2.  Runner instructs Android via CDP (`http://android:9224` -> `socat` -> `adb forward` -> `chrome`).
3.  Android browses Task (`http://task_container:3000`).
4.  Runner captures screenshot from Android and computes SSIM reward.

## Troubleshooting

If CDP hangs:
1.  Check if `socat` is running in `android-world`: `docker exec android-world ps aux | grep socat`.
2.  Restart forwarding: `docker exec android-world adb forward tcp:9222 localabstract:chrome_devtools_remote`.
