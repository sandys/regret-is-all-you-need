# Android World "Emulator Appliance"

This project provides a robust, Dockerized infrastructure for running Google's `android_world` benchmark, orchestrated by `prime-environments`.

## Architecture

We utilize an **"Emulator Appliance"** pattern to solve the complexity of running Android Emulators (KVM, SDKs, System Images) and the `android_world` server (Python 3.11, gRPC) reliably across different host environments.

### 1. The Appliance (Docker Image)
Instead of installing the Android SDK and Emulator on your host machine, we package everything into a single Docker image (`android_world_budtmo`).
*   **Base**: `budtmo/docker-android` (Handles KVM, Emulator lifecycle, and X11/Web rendering).
*   **Layer**: `android_world` dependencies, Python 3.11 server, and auto-start scripts.
*   **Behavior**: When started, it automatically boots the emulator, enables root, disables animations, starts the gRPC interface (port 8554), and the Python API server.

### 2. The Orchestrator (Prime Environments)
We patched `prime-environments` to act as a **Container Orchestrator** rather than a process manager.
*   **Old Way**: `subprocess.Popen("emulator ...")` -> Fragile, depends on host SDK.
*   **New Way**: `subprocess.Popen("docker run ...")` -> Robust, isolated.
*   **Bridging**: It maps Host ports (e.g., 5554, 5555, 8554) to the Container, so the agent running on the host thinks it's talking to a local emulator.

## Prerequisites

*   **Docker**: Installed and running.
*   **KVM**: Your host **must** support virtualization (`/dev/kvm` must exist).
*   **ADB**: `android-tools-adb` installed on the host (to connect to the containers).

## Quick Start

### 1. Build the Appliance
Build the Docker image. This pulls the emulator and compiles dependencies.

```bash
cd android_world
docker build -t android_world_budtmo .
```

### 2. Install Orchestrator
Install the patched python libraries in your environment (Python 3.12+ recommended).

```bash
pip install -e prime_environments
pip install -e android_world
pip install loguru Pillow
```

## Execution

### Standalone (Manual Testing)
Run a single emulator container manually to verify the image works.

```bash
# Launch
docker run -d --privileged --device /dev/kvm -p 5554:5554 -p 5555:5555 -p 8554:8554 --name manual_test android_world_budtmo

# Verify
docker logs -f manual_test
# (Wait for "Emulator is ready!" and "Started GRPC server")

# Cleanup
docker rm -f manual_test
```

### Integrated (Prime Environments)
Run your agents or the included validation script. The orchestrator will automatically spawn containers.

```python
# Run the validation script
python3 validate.py
```

*The script will:*
1.  Launch `android_world_budtmo` container(s).
2.  Wait for boot.
3.  Connect host ADB to the container.
4.  Reset the environment for your agent.

## Troubleshooting

*   **Permissions**: Ensure your user can access `/dev/kvm`. You may need `sudo usermod -aG kvm $USER`.
*   **Ports**: If `adb connect` fails, check if ports 5555/8554 are occupied on your host.
*   **Headless**: The container runs headless by default. To see the screen, map port 6080 (`-p 6080:6080`) and visit `http://localhost:6080`.
