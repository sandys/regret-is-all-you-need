# W8-RL

W8-RL is a Ray-distributed RL training framework for web agents. It uses ChromiumRL reward signals from WootzApp running in an Android emulator.

**This README is the single source of truth.** Follow it exactly. Do not improvise.

---

## CRITICAL RULES

Before doing anything, read and understand these rules:

1. **EVERYTHING RUNS IN DOCKER.** Never run Python, tests, or scripts on the host.
2. **SNAPSHOT EMULATOR IS MANDATORY.** You must create a golden snapshot before training.
3. **REBUILD AFTER CODE CHANGES.** Always rebuild containers after modifying any code.
4. **USE THE SCRIPTS.** Do not run `docker compose` commands directly.
5. **NO FALLBACKS.** If something fails, fix it. Do not work around it.

---

## Table of Contents

1. [Initial Setup](#initial-setup) - Do this ONCE when setting up the project
2. [Before Every Training Session](#before-every-training-session) - Do this EVERY time
3. [Running Training](#running-training) - The actual training commands
4. [Verification Commands](#verification-commands) - How to check things are working
5. [Troubleshooting](#troubleshooting) - When things go wrong

---

## Initial Setup

**Do this ONCE when you first set up the project.**

### Step 1: Prerequisites

You need these files and configuration. Do not proceed without them.

```bash
# 1. GCP service account for Gemini API
ls secrets/gcp-service-account.json
# If missing: cp /path/to/your-service-account.json secrets/gcp-service-account.json

# 2. WootzApp APK (ChromiumRL-enabled browser)
ls android_world/docker_setup/apks/WootzApp-x86_64.apk
# If missing: cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/

# 3. Environment variables in .env file
cat .env
# Must contain:
#   TINKER_API_KEY=tml-your-api-key-here
#
# Get your API key from: https://tinker.thinkingmachines.dev
# Create .env file:
#   echo "TINKER_API_KEY=tml-your-key" > .env
```

**STOP if any of these are missing.** Training will fail without them.

### Step 2: Build the Docker Stack

Build all containers. This takes 5-10 minutes the first time.

```bash
# Load environment variables
set -a; source .env; set +a

# Build the full stack (ALL containers, not individual ones)
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
  UV_HTTP_TIMEOUT=300 \
  docker compose -f docker-compose.ray.yml --profile standalone build
```

**IMPORTANT:** Always build the FULL stack. Never build individual containers.

### Step 3: Create the Golden Snapshot

**THIS IS MANDATORY.** The emulator uses snapshots to boot in ~7 seconds instead of 2+ minutes.

```bash
# This script:
# 1. Starts the emulator with clean state (wipes data)
# 2. Waits for full Android boot (~60s)
# 3. Installs WootzApp
# 4. Disables unnecessary system apps
# 5. Saves a validated snapshot
./scripts/create_golden_snapshot.sh w8rl_golden
```

**Expected output:**
```
=== Creating Emulator Snapshot ===
Snapshot name: w8rl_golden
...
Step 3: Waiting for emulator boot...
Emulator boot complete after 55s
Step 4: Waiting for APK installation...
APK installation complete after 10s
Step 5: Disabling unnecessary system apps...
Step 6: Saving snapshot 'w8rl_golden'...
  Validating snapshot...
    ✓ ram.bin: 1070300671 bytes
    ✓ snapshot.pb: 1084 bytes
    ✓ hardware.ini: 4159 bytes
=== Snapshot Created Successfully ===
```

**If APK installation fails:**
```bash
# Wait for system services and retry manually
docker exec android-world adb install -r /android/apks/WootzApp-x86_64.apk
```

### Step 4: Validate the Snapshot

Confirm the snapshot was created correctly:

```bash
./scripts/snapshot_manager.sh validate w8rl_golden
```

**Expected output:**
```
[INFO] Validating snapshot 'w8rl_golden'...
  ✓ ram.bin: 1070300671 bytes
  ✓ snapshot.pb: 1084 bytes
  ✓ hardware.ini: 4159 bytes
[OK] Snapshot validation passed
```

### Step 5: Update docker-compose to Use Golden Snapshot

Edit `docker-compose.ray.yml` and change the snapshot name:

```yaml
# Find this line:
- EMULATOR_SNAPSHOT_NAME=${EMULATOR_SNAPSHOT_NAME:-w8rl_clean}

# Change to:
- EMULATOR_SNAPSHOT_NAME=${EMULATOR_SNAPSHOT_NAME:-w8rl_golden}
```

**Initial setup is complete.** You only need to do Steps 1-5 once.

---

## Before Every Training Session

**Do this EVERY time before running training.**

### Step 1: Rebuild Containers (If Code Changed)

If you modified ANY code in `w8_rl/`, you MUST rebuild:

```bash
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
  docker compose -f docker-compose.ray.yml --profile standalone build
```

**Do not skip this.** Running stale code produces wrong results with no warning.

### Step 2: Start the Stack

```bash
# Start Ray head and Android emulator
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world
```

### Step 3: Wait for Healthy Status

```bash
# Wait for both containers to be healthy
docker compose -f docker-compose.ray.yml --profile standalone ps
```

**Expected output:**
```
NAME            STATUS
android-world   Up 30 seconds (healthy)
ray-head        Up 30 seconds (healthy)
```

**Do not proceed until both show `(healthy)`.** With the golden snapshot, this takes ~17 seconds.

### Step 4: Verify CDP Connection

```bash
curl -s http://localhost:9224/json/version | head -1
```

**Expected output:**
```json
{"Browser":"Chrome/...","Protocol-Version":"1.3",...}
```

**If this fails:** The emulator is not ready. Wait and retry.

---

## Running Training

### Design2Code Training

```bash
./scripts/train.sh @design2code \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --num-steps 100 \
    --group-size 4 \
    --groups-per-batch 4 \
    --learning-rate 4e-5 \
    --lora-rank 32 \
    --max-tokens 8192 \
    --hard-task-bias 0.7 \
    --output-dir output/design2code
```

### SWE-bench Training

```bash
./scripts/train.sh @swebench \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --num-steps 100 \
    --group-size 4 \
    --groups-per-batch 4 \
    --learning-rate 4e-5 \
    --lora-rank 32 \
    --max-tokens 24576 \
    --hard-task-bias 0.7 \
    --output-dir output/swebench
```

### Sanity Check (Stub Policy)

For testing the infrastructure without real training:

```bash
./scripts/train.sh @design2code \
    --policy stub \
    --num-steps 2 \
    --limit 2 \
    --group-size 2 \
    --groups-per-batch 1
```

**Expected output includes:**
```
=== Training Step 1/2 ===
...
reward/mean: 0.65
...
=== Training Step 2/2 ===
...
Training complete!
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `Qwen/Qwen3-4B-Instruct-2507` | Base model for training |
| `--num-steps` | `100` | Number of training steps |
| `--group-size` | `4` | Rollouts per task (GRPO K) |
| `--groups-per-batch` | `4` | Tasks per training step |
| `--learning-rate` | `4e-5` | Adam learning rate |
| `--lora-rank` | `32` | LoRA rank |
| `--max-tokens` | `8192` | Max generation tokens |
| `--hard-task-bias` | `0.7` | Fraction of hard tasks (0.0-1.0) |
| `--hard-threshold` | `5` | Difficulty >= this = "hard" |
| `--limit` | None | Limit number of tasks |
| `--policy` | `tinker` | Policy type (`tinker` or `stub`) |
| `--output-dir` | `output/<benchmark>` | Where to save results |

---

## Verification Commands

### Check Container Status

```bash
docker compose -f docker-compose.ray.yml --profile standalone ps
```

### Check CDP Connection

```bash
curl -s http://localhost:9224/json/version
```

### Check Ray Dashboard

```bash
curl -s http://localhost:8265/api/version
```

### List Available Snapshots

```bash
./scripts/snapshot_manager.sh list
```

### Validate a Snapshot

```bash
./scripts/snapshot_manager.sh validate w8rl_golden
```

### Check Training Output

```bash
cat output/design2code/training_summary.json
```

---

## Troubleshooting

### Problem: Emulator takes >30 seconds to boot

**Cause:** Snapshot not being used or corrupt.

**Fix:**
```bash
# Validate the snapshot
./scripts/snapshot_manager.sh validate w8rl_golden

# If validation fails, recreate it
./scripts/create_golden_snapshot.sh w8rl_golden
```

### Problem: CDP connection fails

**Cause:** Emulator not ready or CDP bridge not started.

**Fix:**
```bash
# Check container status
docker compose -f docker-compose.ray.yml --profile standalone ps

# If not healthy, restart
docker compose -f docker-compose.ray.yml --profile standalone restart android-world

# Wait for healthy status (up to 30 seconds with snapshot)
sleep 30
curl http://localhost:9224/json/version
```

### Problem: APK installation fails during snapshot creation

**Cause:** Android services not fully started.

**Fix:**
```bash
# Wait for system to stabilize
sleep 30

# Install manually
docker exec android-world adb install -r /android/apks/WootzApp-x86_64.apk
```

### Problem: Training hangs or times out

**Cause:** Stale containers or Ray connection issues.

**Fix:**
```bash
# Stop everything
docker compose -f docker-compose.ray.yml --profile standalone down

# Rebuild
docker compose -f docker-compose.ray.yml --profile standalone build

# Start fresh
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world

# Wait for healthy
sleep 30

# Retry training
./scripts/train.sh @design2code --policy stub --num-steps 1
```

### Problem: "Container not running" errors

**Cause:** Containers not started.

**Fix:**
```bash
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world
```

### Problem: Permission denied on docker.sock

**Cause:** DOCKER_GID not set.

**Fix:**
```bash
export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
docker compose -f docker-compose.ray.yml --profile standalone build
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Host Machine                         │
│                                                             │
│  ./scripts/train.sh  ─────────────────────────────────────┐ │
│         │                                                 │ │
│         ▼                                                 │ │
│  ┌─────────────────────────────────────────────────────┐  │ │
│  │              Docker Compose Stack                    │  │ │
│  │                                                     │  │ │
│  │  ┌─────────────┐    ┌─────────────────────────────┐ │  │ │
│  │  │  ray-head   │    │       android-world         │ │  │ │
│  │  │             │    │                             │ │  │ │
│  │  │ Ray Cluster │    │  ┌─────────────────────┐   │ │  │ │
│  │  │ Coordinator │    │  │  Android Emulator   │   │ │  │ │
│  │  │             │    │  │  (Golden Snapshot)  │   │ │  │ │
│  │  │  Dashboard  │    │  │         │           │   │ │  │ │
│  │  │  :8265      │    │  │    ┌────┴────┐      │   │ │  │ │
│  │  └─────────────┘    │  │    │ WootzApp │      │   │ │  │ │
│  │                     │  │    │ (CDP)    │      │   │ │  │ │
│  │                     │  │    └────┬────┘      │   │ │  │ │
│  │                     │  └─────────│───────────┘   │ │  │ │
│  │                     │            │               │ │  │ │
│  │                     │     CDP Bridge (:9224)     │ │  │ │
│  │                     └─────────────────────────────┘ │  │ │
│  │                                                     │  │ │
│  └─────────────────────────────────────────────────────┘  │ │
│                                                           │ │
└───────────────────────────────────────────────────────────┘ │
```

### Boot Time Breakdown

With golden snapshot:
- Container start: ~1s
- Emulator snapshot load: ~6s
- CDP bridge ready: ~10s
- **Total: ~17s**

Without snapshot (cold boot):
- Container start: ~1s
- Emulator cold boot: ~90-180s
- CDP bridge ready: ~10s
- **Total: 100-190s**

**The golden snapshot provides a 6-10x speedup.**

---

## Benchmark Structure

```
w8_storage/
├── design2code/
│   ├── policy.json      # LLM prompts and action format
│   ├── config.json      # Training defaults
│   └── tasks/           # Task directories
│       ├── design2code_0000/
│       │   ├── metadata.json
│       │   ├── reference.png
│       │   └── reference.html
│       └── ...
│
└── swebench/
    ├── policy.json
    ├── config.json
    └── tasks/
        ├── django__django-10914/
        │   ├── metadata.json
        │   └── rubric.json
        └── ...
```

---

## Reward Signals

### Design2Code

| Signal | Weight | Description |
|--------|--------|-------------|
| Ground truth | 40% | CLIP/SSIM/text match against reference |
| Visual | 20% | Screenshot SSIM |
| Semantic | 20% | Accessibility tree comparison |
| ChromiumRL | 20% | Browser performance signals |

### SWE-bench (with tests)

| Signal | Weight | Description |
|--------|--------|-------------|
| Test pass rate | 30% | FAIL_TO_PASS execution |
| Rubric | 15% | LLM fact evaluation |
| Patch similarity | 15% | Comparison to gold patch |
| Semantic | 15% | Accessibility tree |
| ChromiumRL | 15% | Browser signals |
| Visual | 10% | Screenshot SSIM |

---

## Files Reference

### Scripts

| Script | Purpose |
|--------|---------|
| `scripts/train.sh` | Main training entry point |
| `scripts/create_golden_snapshot.sh` | Create emulator snapshot |
| `scripts/snapshot_manager.sh` | Manage snapshots (list/validate/export/import) |
| `scripts/run_all_tasks.sh` | Run SWE-bench evaluation |

### Core Code

| File | Purpose |
|------|---------|
| `w8_rl/tinker/dataset.py` | Task batching with hard task biasing |
| `w8_rl/tinker/env_adapter.py` | Environment adapter for Tinker |
| `w8_rl/openhands/reward_collector.py` | Reward signal collection |
| `w8_rl/rewards/chromiumrl.py` | ChromiumRL signal extraction |

### Docker

| File | Purpose |
|------|---------|
| `docker-compose.ray.yml` | Main compose file |
| `android_world/Dockerfile` | Emulator container |
| `android_world/docker_setup/start_emu_headless.sh` | Emulator startup with snapshot support |

---

## Do Not

- Do not run Python scripts on the host machine
- Do not skip the golden snapshot creation
- Do not build individual containers (always build the full stack)
- Do not proceed if containers are not healthy
- Do not use cold boot for training (too slow)
- Do not modify docker-compose commands in scripts
- Do not add `--dry-run` to production training
- Do not ignore validation failures
