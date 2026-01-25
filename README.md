# W8-RL (w8-rl)

W8-RL is a **Ray-distributed rollout framework** for web-agent RL that uses **ChromiumRL visual/semantic reward signals** from a real browser (WootzApp). The system runs entirely in Docker and exposes two **commercial-compatibility paths** on top of the same EnvActor core:

- **SkyRL compatibility** (BaseTextEnv interface, Ray-backed)
- **OpenEnv compatibility** (HTTP over Ray Serve)

Both interfaces run the **same task execution path**: tasks are built/started by EnvActor, rendered in the emulator browser, and rewards are computed from ChromiumRL signals + Design2Code ground truth.

---

## ⚠️ IMPORTANT: Use the Scripts (Do NOT run `docker compose` directly)

**Do not run `docker compose` manually** unless you explicitly export `DOCKER_GID` first.  
If you skip this, Docker socket permissions default to **118** and you will hit:
```
PermissionError: [Errno 13] Permission denied: /var/run/docker.sock
```

✅ **Always use the provided scripts** (they auto-detect `DOCKER_GID`):
- `./scripts/run_design2code_skyrl.sh`
- `./scripts/run_design2code_openenv.sh`
- `./scripts/run_all_tasks.sh`

If you *must* run compose directly:
```bash
export DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
docker compose -f docker-compose.ray.yml --profile standalone up -d ray-head android-world
```

---

## Contents

- [Prerequisites](#prerequisites)
- [Build the Stack (Required)](#build-the-stack-required)
- [Run Design2Code (SkyRL)](#run-design2code-skyrl)
- [Run Design2Code (OpenEnv)](#run-design2code-openenv)
- [Train Design2Code (Tinker RL)](#train-design2code-tinker-rl)
- [Run SWE-bench-verified](#run-swe-bench-verified)
- [Canary Tasks](#canary-tasks)
- [Outputs & Reward Curves](#outputs--reward-curves)
- [AVD Snapshot Caching](#avd-snapshot-caching)
- [Lint & Tests (Docker)](#lint--tests-docker)
- [Architecture (Execution Paths)](#architecture-execution-paths)
- [File Glossary](#file-glossary)
- [Troubleshooting](#troubleshooting)

---

## Prerequisites

1) **GCP Service Account** (for Gemini / OpenHands)
```bash
mkdir -p secrets
cp /path/to/your-service-account.json secrets/gcp-service-account.json
```

2) **WootzApp APK** (ChromiumRL-enabled browser)
```bash
cp /path/to/WootzApp-x86_64.apk android_world/docker_setup/apks/
```

3) **Docker** (BuildKit enabled), x86_64 host, 16GB+ RAM.

---

## Build the Stack (Required)

Everything runs in Docker. Build once before any runs:

```bash
UV_HTTP_TIMEOUT=300 docker compose -f docker-compose.ray.yml --profile standalone build
```

This builds:
- `ray-head` (Ray cluster coordinator + Ray Serve)
- `ray-worker` (evaluation + OpenHands)
- `android-world` (Android emulator + WootzApp)

---

## Run Design2Code (SkyRL)

SkyRL runs **Ray-backed BaseTextEnv** (external-policy mode). EnvActor owns the task container + browser; OpenHands supplies actions.

```bash
./scripts/run_design2code_skyrl.sh design2code_0000 \
  --episodes 1 \
  --policy openhands
```

**Design2Code requires a SUBMIT action**. If the agent never submits HTML, the run **fails explicitly**.

Optional controls:
- `--max-steps 16` (episode horizon)
- `--output /home/ray/app/output/skyrl_results.jsonl`

---

## Run Design2Code (OpenEnv)

OpenEnv runs **Ray Serve + FastAPI** on `ray-head`, while the **OpenHands client runs in `ray-worker`**.

```bash
./scripts/run_design2code_openenv.sh design2code_0000 --use-openhands
```

Reference HTML path (no OpenHands):
```bash
./scripts/run_design2code_openenv.sh design2code_0000 --use-reference-html
```

Episodes/curves:
```bash
./scripts/run_design2code_openenv.sh design2code_0000 --use-openhands --episodes 3
```

Notes:
- OpenEnv server is started in `ray-head` (Ray Serve deployment).
- Client always talks to `http://ray-head:8000` by default.
- Both paths go through EnvActor + emulator browser for reward.
- **Design2Code requires a SUBMIT action**. If submit never happens, the server returns an error.
- **OpenEnv saves output JSONL + reward curves + generated HTML**:
  - `/home/ray/app/output/openenv_results.jsonl`
  - `/home/ray/app/output/openenv_results.steps.jsonl`
  - `/home/ray/app/output/openenv_results.steps.csv`
- `/home/ray/app/output/openenv_results.episode0.generated.html`

---

## Run Design2Code (Tinker)

Tinker runs **Ray-backed EnvActor** directly with the Tinker sampling API.
This run uses a **global token budget** plus a **per-step cap**.

Example run (task-dir mode, 3 episodes, 3M token budget):
```bash
./scripts/run_design2code_tinker.sh --task-dir tasks --limit 12 \
  --policy tinker \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --episodes 3 \
  --max-tokens 4096 \
  --max-total-tokens 3000000
```

Outputs:
- `/home/ray/app/output/tinker_results.jsonl`
- `/home/ray/app/output/tinker_summary.json`

Note:
- The repo currently ships **5 Design2Code tasks** (`tasks/design2code_*`). If you pass `--limit 12`,
  only the available tasks are used and repeated across episodes.

---

## Train Design2Code (Tinker RL)

Tinker RL Training performs **actual gradient updates** using GRPO (Group Relative Policy Optimization).
Unlike the rollout script above, this script:
- Samples multiple responses per task (group_size)
- Computes per-group advantages (reward - mean)
- Calls `forward_backward` to compute gradients
- Calls `optim_step` to update LoRA weights

### Prerequisites

```bash
# Get Tinker API key from console
export TINKER_API_KEY='your-tinker-api-key'
```

### Basic Training Run

```bash
./scripts/train_design2code_tinker.sh \
    --task-dir tasks \
    --limit 5 \
    --group-size 4 \
    --num-steps 10
```

### Full Training with DeepCoder Hyperparameters

```bash
./scripts/train_design2code_tinker.sh \
    --task-dir tasks \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --learning-rate 4e-5 \
    --lora-rank 32 \
    --group-size 8 \
    --groups-per-batch 4 \
    --max-tokens 24576 \
    --num-steps 100 \
    --output-dir output/tinker_train
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `Qwen/Qwen3-4B-Instruct-2507` | Base model for sampling/training |
| `--learning-rate` | `4e-5` | Adam learning rate |
| `--lora-rank` | `32` | LoRA rank for parameter-efficient training |
| `--group-size` | `8` | Rollouts per task (GRPO K) |
| `--groups-per-batch` | `1` | Tasks per training step |
| `--max-tokens` | `24576` | Max generation tokens |
| `--num-steps` | `100` | Number of training steps |

### Outputs

```
output/tinker_train/
├── metrics.jsonl          # Per-step metrics (reward, loss, etc.)
├── training_summary.json  # Final summary with avg metrics
└── trajectories/          # Raw trajectory data (optional)
```

### Example Training Summary

```json
{
  "num_steps": 3,
  "total_tokens": 8219,
  "duration_s": 397.5,
  "final_metrics": {
    "reward_mean": 0.591,
    "reward_correct": 1.0
  },
  "avg_metrics": {
    "reward_mean": 0.548
  }
}
```

### Testing Without API Key

```bash
# Use stub policy for flow testing
./scripts/train_design2code_tinker.sh \
    --task-dir tasks \
    --policy stub \
    --num-steps 2
```

---

## Run SWE-bench-verified

SWE-bench-verified tasks run via the **Ray rollout path** (EnvActor → Coordinator → PolicyBackend).

```bash
./scripts/run_all_tasks.sh --task django__django-10914
```

Multiple tasks:
```bash
./scripts/run_all_tasks.sh --limit 5
```

---

## Canary Tasks

Simple UI sanity tasks:
```bash
./scripts/run_all_tasks.sh --task canary_click
./scripts/run_all_tasks.sh --task canary_scroll
```

---

## Outputs & Reward Curves

Both `SkyRL` and `OpenEnv` execution paths now produce a standardized set of rich artifacts for easier debugging and analysis.

### SkyRL Output (`output/instances/`)

The SkyRL path (`run_design2code_skyrl.sh`) saves its output to `output/instances/{task_id}/attempt_{N}/`. A typical directory contains:

*   **`agent_patch.diff`**: The clean HTML code generated by the agent.
*   **`rewards.json`**: A detailed breakdown of all calculated rewards (Visual, Semantic, ChromiumRL, and Ground Truth).
*   **`tree_agent.json`**: The full accessibility tree of the agent's rendered page.
*   **`reference_screenshot.png`**: A copy of the target reference image.
*   **`generated_screenshot.png`**: A screenshot of the agent's rendered HTML.

### OpenEnv Output (`output/openenv_instances/`)

The OpenEnv path (`run_design2code_openenv.sh`) is now aligned with the SkyRL structure and saves its output to a separate directory: `output/openenv_instances/{task_id}/attempt_{N}/`.

This directory contains **all the same files as the SkyRL output**, plus one additional file for debugging:

*   **`openenv_response.json`**: The complete, raw JSON response from the OpenEnv web server. This file contains all signals, the base64-encoded screenshot, and server metadata, serving as a "source of truth" for the API interaction.


---

## AVD Snapshot Caching

The emulator can quick-boot from snapshots (faster start):

```bash
EMULATOR_REHYDRATE_AVD=1 EMULATOR_SNAPSHOT_ENABLE=1 ./scripts/run_design2code_skyrl.sh design2code_0000
```

Cold boot (no snapshot):
```bash
EMULATOR_REHYDRATE_AVD=0 EMULATOR_SNAPSHOT_ENABLE=0 ./scripts/run_design2code_skyrl.sh design2code_0000
```

Defaults are configured in `docker-compose.ray.yml` via:
- `EMULATOR_REHYDRATE_AVD`
- `EMULATOR_SNAPSHOT_ENABLE`
- `EMULATOR_SNAPSHOT_NAME`

---

## Lint & Tests (Docker)

All lint/tests run inside Docker. Lints are enforced for every runtime fix.

```bash
UV_HTTP_TIMEOUT=300 docker compose -f docker-compose.ray.yml --profile standalone build ray-worker

# Lint suite
 docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  ray-worker python -m pytest tests/lint -v
```

---

## Architecture (Execution Paths)

All interfaces run **through EnvActor** and the emulator browser. The difference is the client/API surface:

1) **SkyRL (BaseTextEnv)**
```
OpenHands → SkyRL adapter (RayBackedTextEnv) → EnvActor → Emulator → Rewards
```

2) **OpenEnv (HTTP / Ray Serve)**
```
OpenHands client → OpenEnv HTTP (Ray Serve) → EnvActor → Emulator → Rewards
```

3) **Ray rollout path (training)**
```
EnvActor → InferenceRouter → PolicyBackend → TrainerActor
```

---

## File Glossary

Core rollout:
- `w8_rl/rollout/env_actor.py` — EnvActor FSM + ChromiumRL integration
- `w8_rl/rollout/coordinator.py` — Ray orchestration
- `w8_rl/rollout/inference_router.py` — per-node batch router
- `w8_rl/rollout/trainer_actor.py` — trajectory buffer

SkyRL compatibility:
- `w8_rl/skyrl/env/ray_backed_env.py` — BaseTextEnv adapter (Ray)
- `w8_rl/skyrl/stub_runner.py` — OpenHands evaluation runner
- `scripts/run_design2code_skyrl.sh` — SkyRL entrypoint

OpenEnv compatibility:
- `w8_rl/openenv/serve_app.py` — Ray Serve HTTP app
- `w8_rl/openenv/session_manager.py` — session ↔ EnvActor mapping
- `scripts/run_design2code_openenv.sh` — OpenEnv entrypoint

Tinker RL:
- `w8_rl/tinker/training.py` — GRPO training utilities (advantages, data assembly)
- `w8_rl/tinker/env_adapter.py` — Tinker-compatible env interface
- `w8_rl/tinker/renderer.py` — Observation tokenization
- `scripts/train_design2code_tinker.py` — Main training script with GRPO loop
- `scripts/train_design2code_tinker.sh` — Docker wrapper for training

Tasks:
- `w8_rl/tasks/executor.py` — build/start task containers
- `tasks/` — task definitions (Design2Code, SWE-bench-verified)

---

## Key Fixes & Learnings (January 2026)

This branch underwent significant fixes to align its reward calculation and output generation with the original `skyrl` project's standards.

### 1. **Fixed "Hardcoded" Rewards (ChromiumRL & Semantic)**

*   **Problem:** Both ChromiumRL and Semantic rewards were consistently returning `1.0` ("perfect score"). This was not a hardcoded value, but a fallback that was triggered because the underlying browser signals and reference files were not being accessed correctly.
*   **Fixes:**
    *   **ChromiumRL:** The logic was updated to implement the mandatory **"Renderer Warmup Pattern"**. This involves loading the page, enabling tracing, and then reloading the page to ensure the browser's performance hooks are active when signals are captured. This now produces real metrics for GPU memory, compositor layers, etc.
    *   **Semantic:** The file path resolution was made more robust. The system now correctly finds the `reference.html` file inside the Docker container, allowing for a true comparison between the agent's generated accessibility tree and the gold standard.
*   **Result:** The system now generates real, meaningful reward signals for both ChromiumRL and Semantic evaluations, providing accurate feedback on agent performance.

### 2. **Standardized Artifact Generation**

*   **Problem:** The different ways of running tasks (`SkyRL` vs. `OpenEnv`) produced inconsistent outputs. The `SkyRL` path produced detailed, structured directories, while the `OpenEnv` path only saved a single flat JSON file. Additionally, the saved code (`agent_patch.diff`) was often corrupted with action tags.
*   **Fixes:**
    *   **Consistent Output Structure:** The `OpenEnv` script (`run_design2code_openenv.sh`) has been updated to produce the exact same structured output as the `SkyRL` script.
    *   **Separate Directories:** To prevent conflicts, `SkyRL` outputs are saved in `output/instances/`, while `OpenEnv` outputs are now saved in `output/openenv_instances/`.
    *   **Clean Code Extraction:** The logic for extracting HTML from the agent's `submit` action was made more robust. It now correctly removes all `<action>` tags and JSON wrappers, ensuring `agent_patch.diff` contains only pure HTML.
*   **Result:** Both run paths now produce a consistent, easy-to-analyze set of artifacts, including `rewards.json`, `agent_patch.diff`, `tree_agent.json`, and screenshots.

### 3. **New `openenv_response.json` Artifact**

*   **Purpose:** To aid in debugging the API-driven `OpenEnv` path, a new artifact is now saved: `openenv_response.json`.
*   **Content:** This file contains the complete, raw JSON response from the OpenEnv web server, including all signals, the base64-encoded screenshot, and server metadata. It serves as the "source of truth" for what the server reported for a given run.

---

## Key Fixes & Learnings (January 2026)

This branch underwent significant fixes to align its reward calculation and output generation with the original `skyrl` project's standards.

### 1. **Fixed "Hardcoded" Rewards (ChromiumRL & Semantic)**

*   **Problem:** Both ChromiumRL and Semantic rewards were consistently returning `1.0` ("perfect score"). This was not a hardcoded value, but a fallback that was triggered because the underlying browser signals and reference files were not being accessed correctly.
*   **Fixes:**
    *   **ChromiumRL:** The logic was updated to implement the mandatory **"Renderer Warmup Pattern"**. This involves loading the page, enabling tracing, and then reloading the page to ensure the browser's performance hooks are active when signals are captured. This now produces real metrics for GPU memory, compositor layers, etc.
    *   **Semantic:** The file path resolution was made more robust. The system now correctly finds the `reference.html` file inside the Docker container, allowing for a true comparison between the agent's generated accessibility tree and the gold standard.
*   **Result:** The system now generates real, meaningful reward signals for both ChromiumRL and Semantic evaluations, providing accurate feedback on agent performance.

### 2. **Standardized Artifact Generation**

*   **Problem:** The different ways of running tasks (`SkyRL` vs. `OpenEnv`) produced inconsistent outputs. The `SkyRL` path produced detailed, structured directories, while the `OpenEnv` path only saved a single flat JSON file. Additionally, the saved code (`agent_patch.diff`) was often corrupted with action tags.
*   **Fixes:**
    *   **Consistent Output Structure:** The `OpenEnv` script (`run_design2code_openenv.sh`) has been updated to produce the exact same structured output as the `SkyRL` script.
    *   **Separate Directories:** To prevent conflicts, `SkyRL` outputs are saved in `output/instances/`, while `OpenEnv` outputs are now saved in `output/openenv_instances/`.
    *   **Clean Code Extraction:** The logic for extracting HTML from the agent's `submit` action was made more robust. It now correctly removes all `<action>` tags and JSON wrappers, ensuring `agent_patch.diff` contains only pure HTML.
*   **Result:** Both run paths now produce a consistent, easy-to-analyze set of artifacts, including `rewards.json`, `agent_patch.diff`, `tree_agent.json`, and screenshots.

### 3. **New `openenv_response.json` Artifact**

*   **Purpose:** To aid in debugging the API-driven `OpenEnv` path, a new artifact is now saved: `openenv_response.json`.
*   **Content:** This file contains the complete, raw JSON response from the OpenEnv web server, including all signals, the base64-encoded screenshot, and server metadata. It serves as the "source of truth" for what the server reported for a given run.

---

## Troubleshooting

- **Ray not reachable**: ensure `ray-head` is up (`docker compose ... up -d ray-head`).
- **OpenEnv not healthy**: check Ray Serve logs in `ray-head` (`/tmp/openenv_serve.log`).
- **CDP not ready**: `android-world` must be healthy; use `curl http://localhost:9224/json/version`.
- **Slow startup**: enable AVD snapshot caching (see above).

---

## Development Guidelines

- All runtime bugs must be paired with a lint rule (see `tests/lint/`).
- No local Ray fallback allowed (must connect to cluster).
- All runs must happen inside Docker containers.
