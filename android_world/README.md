# AndroidWorld

<!-- mdlint off(WHITESPACE_LINE_LENGTH) -->

[![Unittests](https://github.com/google-research/android_world/actions/workflows/pytest.yml/badge.svg)](https://github.com/google-research/android_world/actions/workflows/pytest.yml)

<p align="center">
<a href="https://google-research.github.io/android_world/">Website</a> •
<a href="https://arxiv.org/pdf/2405.14573">Paper</a> •
<a href="https://google-research.github.io/android_world/task_list.html">Tasks</a> •
<a href="https://docs.google.com/spreadsheets/d/1cchzP9dlTZ3WXQTfYNhh3avxoLipqHN75v1Tb86uhHo/edit?gid=0#gid=0">Leaderboard</a>
</p>

![Overview](assets/overview.png)

**AndroidWorld** is an environment for building and benchmarking autonomous
computer control agents.

It runs on a live Android emulator and contains a highly reproducible benchmark
of 116 hand-crafted tasks across 20 apps, which are dynamically instantiated
with randomly-generated parameters to create millions of unique task variations.

In addition to the built-in tasks, AndroidWorld also supports the popular web benchmark, MiniWoB++ from [Liu et al.](http://arxiv.org/abs/1802.08802).

Key features of AndroidWorld include:

* 📝 **116 diverse tasks** across 20 real-world apps
* 🎲 **Dynamic task instantiation** for millions of unique variations
* 🏆 **Durable reward signals** for reliable evaluation
* 🐳 **Experimental Docker Support** for simplified setup and consistent environments (as of 06/02/2025)
* 🌐 **Open environment** with access to millions of Android apps and websites
* 💾 **Lightweight footprint** (2 GB memory, 8 GB disk)
* 🔧 **Extensible design** to easily add new tasks and benchmarks
* 🖥️ **Integration with MiniWoB++** web-based tasks

See demo videos on our [website](https://google-research.github.io/android_world/).

## Why Android Chrome?

Most AI agent benchmarks train on desktop browsers. We deliberately chose Android Chrome, and here's why:

### Mobile-First Reality

| Metric | Desktop | Mobile |
|--------|---------|--------|
| Global web traffic | ~40% | **~60%** |
| Smartphone users | - | **4B+** |
| Primary interaction model | Mouse + keyboard | **Touch** |

Training agents on desktop means training for the minority of real-world usage.

### Harder Environment → More Robust Agents

Android Chrome provides a more constrained environment:
- **Limited viewport** forces agents to handle scrolling, responsive layouts
- **Touch semantics** (tap, swipe, long-press) are richer than click
- **Resource constraints** teach efficient interaction patterns

Research shows transfer from hard→easy environments works better than easy→hard.

### Capabilities Desktop Agents Lack

| Capability | Desktop Chrome | Android Chrome |
|------------|----------------|----------------|
| Mobile web (real, not emulated) | ❌ | ✅ |
| Native Android apps | ❌ | ✅ |
| Touch gestures | ❌ | ✅ |
| Cross-app workflows | ❌ | ✅ |
| PWA install/offline behavior | ❌ Approximated | ✅ Real |
| Mobile enterprise apps | ❌ | ✅ |

### Unified Native + Web Environment

AndroidWorld is unique in combining:
- **Native Android UI** (buttons, lists, system dialogs)
- **WebViews** embedded in apps
- **Chrome browser** with full CDP access
- **Cross-app interactions** (share intents, deep links)

This trains agents that understand the full spectrum of modern app interactions, not just web pages.

### Blue Ocean Positioning

While competitors focus on desktop:
- Claude Computer Use → Desktop
- OpenAI Operator → Desktop
- Browser-use agents → Desktop

**AndroidWorld is the only environment training mobile-native AI agents.**

## Installation

1. Set up the Android Emulator
   1. Download Android Studio [here](https://developer.android.com/studio?gad_source=1&gclid=Cj0KCQjw3ZayBhDRARIsAPWzx8oLcadBD0vAq8xmUutaunLGSzhgEtLz4xVZ_SpV4G0xJazS7LxQkDsaAuveEALw_wcB&gclsrc=aw.ds)
   2. Create an Android Virtual Device (AVD) by following these instructions. For hardware select **Pixel 6**, for System Image select **Tiramisu, API Level 33**, and choose AVD name as **AndroidWorldAvd**. [Watch the setup video.](https://github.com/google-research/android_world/assets/162379927/efc33980-8b36-44be-bb2b-a92d4c334a50)

1. Launch the Android Emulator from the command line

    Launch the emulator from the command line, not using the Android Studio UI,
    with the `-grpc 8554` flag which is needed communication with accessibility
    forwarding app.

    ```bash
    # Typically it's located in ~/Android/Sdk/emulator/emulator or
    # ~/Library/Android/sdk/emulator/emulator
    EMULATOR_NAME=AndroidWorldAvd # From previous step
    ~/Library/Android/sdk/emulator/emulator -avd $EMULATOR_NAME -no-snapshot -grpc 8554
    ```

1. [Optional] It's recommended to use `conda`, which you can download [here](https://docs.anaconda.com/free/miniconda/miniconda-install/).

    ```
    conda create -n android_world python=3.11.8
    conda activate android_world
    ```

1. Install AndroidWorld. *Note: Python 3.11 or above is required.*

    ```python
    git clone https://github.com/google-research/android_world.git
    cd ./android_world
    pip install -r requirements.txt
    python setup.py install
    ```

1. Add model provider APIs as environment variables.

    ```bash
    # Add to .bashrc.
    export OPENAI_API_KEY=your-key
    export GCP_API_KEY=your-key
    ```

1. Install `ffmpeg`, if not already installed.

    ```bash
    # Linux (Ubuntu/Debian)
    # sudo apt update && sudo apt install ffmpeg

    # macOS
    brew install ffmpeg
    ```

## Quickstart

Run the `minimal_task_runner.py` script to see the basic mechanics of
AndroidWorld components. It initializes the environment, sets up a task, and
runs the default agent, M3A, on it.
```bash
python minimal_task_runner.py --task=ContactsAddContact
```

If you don't specify a task, a random task will be selected. *NOTE: If you want
to try open-source apps, i.e. not included with Android OS, please run
`--perform_emulator_setup` in the script below.*

**Note on Model Cost:** The `minimal_task_runner.py` script uses a legacy model `gpt-4-turbo-2024-04-09` by default. This model can be expensive. For serious usage, you can switch to a more cost-effective model, by modifying the `model_name` in the script.

## Docker Support (Experimental)

AndroidWorld now offers Docker support. This allows you to run the Android
environment and server within a Docker container, which can simplify setup and
ensure a consistent environment.

**Note:** This feature is experimental and has not been extensively tested.

### Quick Start with Docker Compose (Recommended)

**Important:** Use the root `docker-compose.yml` in the SWE-RL project directory, not this subdirectory.

```bash
# From SWE-RL project root:
cd /path/to/SWE-RL

# Build and start the Android emulator
docker compose up android -d

# Wait for healthy
until docker compose exec android curl -sf http://localhost:5000/health; do sleep 5; done

# Run tests (containers auto-cleanup on exit)
python scripts/test_wootzapp_tasks.py

# Clean shutdown (removes all containers and networks)
docker compose down --remove-orphans
```

### Network Architecture

The project uses a single Docker network `swe-rl-net` for all containers:

```
┌─────────────────────────────────────────────────────────────┐
│  docker-compose.yml (root - single source of truth)        │
│                                                             │
│  Networks:                                                  │
│    swe-rl-net:                                              │
│      name: swe-rl-net  ← Explicit name, no prefix!          │
│                                                             │
│  Services:                                                  │
│    android:     Android emulator + CDP bridge               │
│                                                             │
│  Test containers (created by Python scripts):               │
│    task-gold-*, task-buggy-*, task-fixed-*                  │
│    (automatically cleaned up by test scripts)               │
└─────────────────────────────────────────────────────────────┘
```

**Key design decision:** The network uses `name: swe-rl-net` to prevent Docker Compose from prefixing it with the project name (which would result in `swe-rl_swe-rl-net`). This ensures consistency between the compose file and Python scripts that create test containers.

### Manual Docker Build

1.  **Build the Docker image:**

    Navigate to the root directory of the `android_world` repository and run:
    ```bash
    # With BuildKit for faster builds (recommended)
    DOCKER_BUILDKIT=1 docker build -t android_world:latest .
    ```

2.  **Run the Docker container:**
    ```bash
    docker run -d --name android_world \
      --privileged \
      -p 5000:5000 \
      -p 9224:9224 \
      --tmpfs /dev/shm:size=2g \
      android_world:latest
    ```
    This will start the Android emulator and the FastAPI server inside the
    container. The server will be accessible on `http://localhost:5000`.

3.  **Wait for the container to be healthy:**
    ```bash
    # Check health (returns 200 when ready)
    curl http://localhost:5000/health
    # {"status":"healthy","emulator":"booted","cdp":"ready"}
    ```

4.  **Interact with the environment:**
    You can see the `scripts/run_suite_on_docker.py` script as an example client
    to interact with the Android environment server running in Docker.

### Exposed Ports

| Port | Service | Description |
|------|---------|-------------|
| 5000 | FastAPI | Android environment API server |
| 9224 | CDP Bridge | Chrome DevTools Protocol for browser automation |
| 6080 | noVNC | Web-based VNC viewer (from base image) |

### Health Check

The `/health` endpoint verifies:
- Android environment is initialized
- Emulator has fully booted (`sys.boot_completed=1`)
- CDP bridge is ready for browser automation

```bash
# Programmatic health check
curl -sf http://localhost:5000/health || echo "Not ready"
```

### Performance Characteristics

| Metric | Typical Value |
|--------|---------------|
| Emulator Boot Time | ~45-60 seconds |
| Memory Usage | ~4 GB |
| Screenshot API | ~6 seconds |
| Health Endpoint | <50ms |

### Resource Limits (docker-compose.yml)

The included `docker-compose.yml` sets sensible resource limits:
- **Memory limit:** 6 GB
- **Memory reservation:** 4 GB
- **CPU limit:** 4 cores
- **CPU reservation:** 2 cores
- **Shared memory:** 2 GB (required for Chrome/emulator)

### Note for Apple Silicon users

There are known [issues](https://github.com/amrsa1/Android-Emulator-image/issues/10) with installing the required package `emulator` on ARM chips (Apple Silicon). To get around this, if building images locally, you should build images for the AMD64/x86_64 instruction set, by running:
```bash
docker buildx build --platform linux/amd64 -t android-emulator:latest .
```

Note, running in a Docker container like this, on an Apple Silicon device will run quite slowly compared to running the Android
Device and Emulator natively (because you end up running an Android Emulator inside a Linux Emulator...).

### Chrome DevTools Protocol (CDP) Bridge

The Docker image includes a CDP bridge that exposes Chrome's DevTools Protocol
for browser automation. This enables programmatic control of Chrome running
inside the Android emulator.

```bash
# Check CDP is available
curl http://localhost:9224/json/version

# List open tabs
curl http://localhost:9224/json/list
```

The CDP bridge:
- Waits for the emulator to boot before starting Chrome
- Launches Chrome with remote debugging enabled
- Applies memory optimization flags for better performance
- Forwards the DevTools socket to port 9224

#### Desktop Mode

To run Chrome in desktop mode (useful for web testing), set the environment variable:

```bash
docker run -d --name android_world \
  --privileged \
  -p 5000:5000 \
  -p 9224:9224 \
  -e CHROME_DESKTOP_MODE=1 \
  android_world:latest
```

### WootzApp Browser Support

The Docker image supports both Chrome and WootzApp browsers. WootzApp is the default browser (configured in `docker-compose.yml`).

#### Browser Selection

Set the `BROWSER` environment variable:

```bash
# Use WootzApp (default)
docker run -e BROWSER=wootzapp ...

# Use Chrome
docker run -e BROWSER=chrome ...
```

#### Custom CDP Socket Name

WootzApp supports custom DevTools socket names via the `--remote-debugging-socket-name` flag. Configure via `CDP_SOCKET_NAME`:

```bash
# docker-compose.yml default
CDP_SOCKET_NAME=wootzapp_world_devtools

# Or override at runtime
docker run -e CDP_SOCKET_NAME=my_custom_socket ...
```

**Note:** Chrome ignores the `--remote-debugging-socket-name` flag and always uses `chrome_devtools_remote`.

#### Important: Command Line File Location (Gotcha!)

Both Chrome and WootzApp read command-line flags from the **same file**:

```
/data/local/tmp/chrome-command-line
```

This is a critical discovery: **WootzApp does NOT use `/data/local/tmp/wootzapp-command-line`**. Despite being a separate browser, WootzApp was built to read from Chrome's command-line file path.

This was discovered by extracting strings from the WootzApp APK:
```bash
# Found in classes.dex:
strings classes.dex | grep "command-line"
# Output: chrome-command-line
```

**Why this matters:**
- If you set flags in `wootzapp-command-line`, they will be ignored
- The `--remote-debugging-socket-name` flag only works when placed in `chrome-command-line`
- The emulator must be `userdebug` build type for command-line flags to be read

#### Modifying WootzApp Source to Use Custom Path

To make WootzApp use `/data/local/tmp/wootzapp-command-line` instead, modify the Chromium source:

**File:** `chrome/android/java/src/org/chromium/chrome/browser/base/SplitCompatApplication.java`

```java
// Before (inherited from Chrome)
private static final String COMMAND_LINE_FILE = "chrome-command-line";

// After (WootzApp-specific)
private static final String COMMAND_LINE_FILE = "wootzapp-command-line";
```

The full path is constructed by combining this constant with the base path from `CommandLineInitUtil.java`:

```java
// Base paths (in CommandLineInitUtil.java)
private static final String COMMAND_LINE_FILE_PATH = "/data/local";
private static final String COMMAND_LINE_FILE_PATH_DEBUG_APP = "/data/local/tmp";

// Result: /data/local/tmp/ + "wootzapp-command-line"
```

**Alternative locations** (depending on codebase version):
- `ChromeApplication.java` - Legacy Chrome / older forks
- `ContentApplication.java` - Base content layer

After modifying, rebuild the APK:
```bash
autoninja -C out/Release chrome_public_apk
```

**Source references:**
- [SplitCompatApplication.java](https://chromium.googlesource.com/chromium/src/+/main/chrome/android/java/src/org/chromium/chrome/browser/base/SplitCompatApplication.java)
- [CommandLineInitUtil.java](https://chromium.googlesource.com/chromium/src/+/main/base/android/java/src/org/chromium/base/CommandLineInitUtil.java)

#### Command Line File Format

The command-line file must start with an underscore:

```bash
# Correct format
echo '_ --disable-fre --remote-debugging-socket-name=wootzapp_world_devtools' > /data/local/tmp/chrome-command-line

# Set permissions
chmod 666 /data/local/tmp/chrome-command-line
```

#### Verifying Configuration

Check that the custom socket is created:

```bash
# Inside container
adb shell "cat /proc/net/unix | grep wootzapp"
# Expected: @wootzapp_world_devtools

# Test CDP connection
curl http://localhost:9224/json/version
```

#### Environment Variables Summary

| Variable | Default | Description |
|----------|---------|-------------|
| `BROWSER` | `wootzapp` | Browser to use (`chrome` or `wootzapp`) |
| `CDP_SOCKET_NAME` | `wootzapp_world_devtools` | Custom DevTools socket name (WootzApp only) |
| `CHROME_DESKTOP_MODE` | `0` | Enable desktop viewport (`1` to enable) |

### APK Install in Docker

You can pre-install APK files that will be automatically installed when the emulator boots.

#### Adding APKs

1. **Add APKs to the directory:**
   ```bash
   # Copy your APK files to the apks directory
   cp /path/to/your/app.apk docker_setup/apks/
   ```

2. **Rebuild and run:**
   ```bash
   docker build -t android_world:latest .
   docker run --privileged -p 5000:5000 -it android_world:latest
   ```

3. **Verify installation:**
   ```bash
   # Check installation logs
   docker logs <container-id> 2>&1 | grep install-apks
   ```

The `install-apks` s6 service will:
- Wait for the emulator to fully boot
- Install each APK using `adb install -r -d` (replace existing, allow downgrades)
- Log success/failure for each APK

**Note:** APK files are not tracked in git (added to `.gitignore`). Add your APKs locally before building.

#### Launching Installed Apps

Use `adb` commands from within the Docker container to interact with installed apps:

```bash
# Get container ID
CONTAINER_ID=$(docker ps -q --filter "ancestor=android_world:latest")

# List installed packages
docker exec $CONTAINER_ID adb shell pm list packages

# Launch Firefox
docker exec $CONTAINER_ID adb shell am start -n org.mozilla.firefox/.App

# Take a screenshot
docker exec $CONTAINER_ID adb exec-out screencap -p > screenshot.png
```

#### Recommended: Firefox for x86_64 Emulator

The Android emulator runs on x86_64 architecture for performance. Many APKs from app stores only include ARM native libraries and won't work. Firefox provides official x86_64 builds:

```bash
# Download Firefox x86_64 APK from Mozilla's FTP
wget -O docker_setup/apks/firefox.apk \
  "https://ftp.mozilla.org/pub/fenix/releases/134.0/android/fenix-134.0-android-x86_64/fenix-134.0.multi.android-x86_64.apk"
```

Browse all Firefox releases at: https://ftp.mozilla.org/pub/fenix/releases/

Each release has architecture-specific builds:
- `fenix-X.X-android-x86_64/` - **Use this for emulators**
- `fenix-X.X-android-arm64-v8a/` - ARM64 physical devices
- `fenix-X.X-android-armeabi-v7a/` - ARM 32-bit devices

#### Split APK Bundles (XAPK/APKM)

For apps distributed as split APK bundles, extract them to a subdirectory:

```bash
# Extract XAPK bundle
unzip MyApp.xapk -d docker_setup/apks/myapp/

# The install script will use: adb install-multiple -r -d <all apks>
```

## Run the benchmark

Note: **Task Step Limits Update**
As of 11/18/2024, the max_steps/step_budget for each task in AndroidWorld have been updated to approximately **2x the human average completion time**. This adjustment ensures agents have sufficient time to complete tasks, while also reducing overhead of running thebenchmark. [Here](https://docs.google.com/spreadsheets/d/1KF-vY0Uy47o0mnursvs-HmS6hreU6U3rPrAjgEfjMK4/edit?usp=sharing) are the per-task updates.

```bash
python run.py \
  --suite_family=android_world \
  --agent_name=t3a_gpt4 \
  --perform_emulator_setup \
  --tasks=ContactsAddContact,ClockStopWatchRunning \  # Optional: Just run on a subset.
```

The first time you run this script, you must install the necessary apps and set
permissions by specifying `--perform_emulator_setup`. This is a one-time setup.
It may take several minutes depending on the connection speed.

Above we specify the optional `--tasks` flag to run on a subset of tasks. Leave
it empty to run on the entire AndroidWorld suite.

The `n_task_combinations` argument specifies how many parameter permutations to
use for each task. For example, for an SMS task, it would correspond to
different phone number/message combinations for each run.

If a run fails part-way through, you can resume it by re-running the script with
the `--checkpoint_dir` flag pointing to the output directory from the original
run.

## Running MiniWoB++ tasks

To run the MiniWoB++ web-based tasks in AndroidWorld, simply set
`--suite_family=miniwob` and `--perform_emulator_setup` in the command above.

A key advantage of running MiniWoB++ tasks is that common input elements are
rendered as native, commonly used Android UI widgets, rather than as HTML. Thus
agents must learn to use universal widgets such as time- and date-pickers:

<p align="center">
   <img src="assets/miniwob.png" style="width:30%">
</p>

## Create your own agent

In addition to the agents we provide [here](https://github.com/google-research/android_world/tree/main/android_world/agents), you can also easily create your own agent and run the benchmark with it as follows.

1. Create an agent class that inherits from [EnvironmentInteractingAgent](https://github.com/google-research/android_world/blob/6e4feb00702735c9a7485f4ae714528a058cb2b7/android_world/agents/base_agent.py#L39C1-L39C44) and implement the [step](https://github.com/google-research/android_world/blob/6e4feb00702735c9a7485f4ae714528a058cb2b7/android_world/agents/base_agent.py#L116) method.
In the current workflow, the agent tries to complete a task in a for loop. In each round, the [step](https://github.com/google-research/android_world/blob/6e4feb00702735c9a7485f4ae714528a058cb2b7/android_world/agents/base_agent.py#L116) method will be called and this is where you implement your agent's logic. A typical approach involves first gathering information like the current screenshot, the UI elements (like buttons, icons) through the AndroidEnv instance within the agent, selecting one of the [supported actions](https://github.com/google-research/android_world/blob/main/android_world/env/json_action.py), executing it through the AndroidEnv and returning an [AgentInteractionResult](https://github.com/google-research/android_world/blob/6e4feb00702735c9a7485f4ae714528a058cb2b7/android_world/agents/base_agent.py#L26). The `done` property on AgentInteractionResult should be set to true to indicate that the task is finished.

2. Import your agent in [run.py](https://github.com/google-research/android_world/blob/main/run.py) and also add it into the [_get_agent](https://github.com/google-research/android_world/blob/15471441ac306ff08bca87454b1b546ae81db7af/run.py#L147) method which takes in your agent's name and return an instance of it.

3. Now you can run the benchmark with your new agent using the command above with the `agent_name` flag changed to your agent's name.

## Adding new tasks

Please see [the guide](https://github.com/google-research/android_world/blob/main/docs/tasks_guide.md) on adding new tasks to AndroidWorld.

## Citation

If you use our environment or data, please cite our paper:

```
@misc{rawles2024androidworlddynamicbenchmarkingenvironment,
      title={AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents},
      author={Christopher Rawles and Sarah Clinckemaillie and Yifan Chang and Jonathan Waltz and Gabrielle Lau and Marybeth Fair and Alice Li and William Bishop and Wei Li and Folawiyo Campbell-Ajala and Daniel Toyama and Robert Berry and Divya Tyamagundlu and Timothy Lillicrap and Oriana Riva},
      year={2024},
      eprint={2405.14573},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2405.14573},
}
```

*This is not an officially supported Google product.*
