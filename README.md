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
- `./scripts/run_design2code_skyrl.sh` — SkyRL evaluation
- `./scripts/run_design2code_openenv.sh` — OpenEnv evaluation
- `./scripts/run_design2code_tinker.sh` — Tinker rollout (inference only)
- `./scripts/train_design2code_tinker.sh` — Tinker RL training (GRPO)
- `./scripts/run_all_tasks.sh` — SWE-bench tasks

Before any Tinker run, make sure your `.env` is exported so `TINKER_API_KEY`
is visible to the scripts:

```bash
set -a; source .env; set +a
```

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
- [Run Design2Code (Tinker)](#run-design2code-tinker)
- [Train Design2Code (Tinker RL)](#train-design2code-tinker-rl)
- [Run SWE-bench-verified](#run-swe-bench-verified)
- [Canary Tasks](#canary-tasks)
- [Outputs & Reward Curves](#outputs--reward-curves)
- [AVD Snapshot Caching](#avd-snapshot-caching)
- [Lint & Tests (Docker)](#lint--tests-docker)
- [Docusaurus Documentation](#docusaurus-documentation)
- [Architecture (Execution Paths)](#architecture-execution-paths)
- [File Glossary](#file-glossary)
- [Key Fixes & Learnings](#key-fixes--learnings-january-2026)
- [Troubleshooting](#troubleshooting)
- [Development Guidelines](#development-guidelines)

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
set -a; source .env; set +a
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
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
This run uses a **global token budget** plus a **per-step cap** and is the
recommended way to evaluate a trained Tinker model on the same emulator + reward stack.

Example evaluation run (task-dir mode, 3 episodes, 3M token budget):
```bash
./scripts/run_design2code_tinker.sh --task-dir tasks --limit 12 \
  --policy tinker \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --episodes 3 \
  --max-tokens 4096 \
  --max-total-tokens 3000000
```

To evaluate a trained model, replace `--model` with the trained model id
emitted by the training run (see training section below). **Important:** Tinker
requires a *sampler path* (not the raw `:train:0` id), so use
`trained_sampler_path.txt` and pass a tokenizer fallback for `tinker://` URLs.

Outputs:
- `/home/ray/app/output/tinker_results.jsonl`
- `/home/ray/app/output/tinker_summary.json`

Note:
- The repo currently ships **5 Design2Code tasks** (`tasks/design2code_*`). If you pass `--limit 12`,
  only the available tasks are used and repeated across episodes.
- **Tokenizer cache prefix:** set `HF_HOME=/home/ray/.cache/huggingface` (or another persistent path)
  so tokenizer/model downloads are cached across runs. If `HF_HUB_ENABLE_HF_TRANSFER=1` is set,
  install `hf_transfer` or unset the flag, otherwise tokenizer download will fail.

---

## Train Design2Code (Tinker RL)

Tinker RL training performs **actual gradient updates** using GRPO
(Group Relative Policy Optimization) on the same EnvActor + emulator reward path.

Unlike the rollout script above, this script:
- Samples multiple responses per task (`--group-size`)
- Computes per-group advantages (`reward - mean(group)`)
- Calls `forward_backward` to compute gradients
- Calls `optim_step` to update LoRA weights
- Produces per-step training metrics that can be plotted as reward curves

### Prerequisites

```bash
# Ensure API keys from .env are exported into your shell
set -a; source .env; set +a
```

### 0) (Recommended) Build the full stack first

```bash
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
  UV_HTTP_TIMEOUT=300 docker compose -f docker-compose.ray.yml --profile standalone build
```

Notes:
- The training script also rebuilds and starts required services.
- This explicit build step is still recommended after dependency changes.

### 1) Quick sanity training run (cheap + fast)

Use this first to confirm the full loop (rollout -> reward -> train) works:

```bash
./scripts/train_design2code_tinker.sh \
    --task-dir tasks \
    --limit 2 \
    --group-size 2 \
    --groups-per-batch 1 \
    --num-steps 1 \
    --max-tokens 1024 \
    --max-total-tokens 3000000 \
    --model Qwen/Qwen3-4B-Instruct-2507
```

### 2) Budgeted real training run (recommended template)

This keeps cost bounded while still producing meaningful reward curves:

```bash
./scripts/train_design2code_tinker.sh \
    --task-dir tasks \
    --limit 12 \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --learning-rate 4e-5 \
    --lora-rank 32 \
    --group-size 4 \
    --groups-per-batch 2 \
    --max-tokens 4096 \
    --num-steps 10 \
    --max-total-tokens 3000000 \
    --output-dir output/tinker_train
```

### 3) Capture the trained model id + sampler path

The trained model id is printed by the Tinker SDK during training and looks like:
`<uuid>:train:0`.  
However, **evaluation must use the sampler path** that training exports:
`tinker://<uuid>:train:0/sampler_weights/<name>`.

Capture logs and extract the model id:

```bash
# Capture logs from the training script
./scripts/train_design2code_tinker.sh ... 2>&1 | tee output/tinker_train/train.log

# Find the trained model id line
rg -n "TrainingClient initialized for model" output/tinker_train/train.log
```

Example log line:

```text
TrainingClient initialized for model 413ca887-9e1e-5ac5-82e4-a15a7722800d:train:0
```

The training script also writes:
- `output/tinker_train/trained_model_id.txt`
- `output/tinker_train/trained_sampler_path.txt`

Use the sampler path **and** a tokenizer fallback for evaluation:

```bash
./scripts/run_design2code_tinker.sh \
    --task-dir tasks \
    --limit 12 \
    --policy tinker \
    --model $(cat output/tinker_train/trained_sampler_path.txt) \
    --tokenizer-model Qwen/Qwen3-4B-Instruct-2507 \
    --episodes 3 \
    --max-tokens 4096 \
    --max-total-tokens 3000000
```

### 4) Compare "before vs after" on Design2Code

1) Run a baseline evaluation with the base model:

```bash
./scripts/run_design2code_tinker.sh --task-dir tasks --limit 12 \
  --policy tinker \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --episodes 3 \
  --max-tokens 4096 \
  --max-total-tokens 3000000 \
  --output-dir output/tinker_eval_base
```

2) Run the trained model evaluation:

```bash
./scripts/run_design2code_tinker.sh --task-dir tasks --limit 12 \
  --policy tinker \
  --model $(cat output/tinker_train/trained_sampler_path.txt) \
  --tokenizer-model Qwen/Qwen3-4B-Instruct-2507 \
  --episodes 3 \
  --max-tokens 4096 \
  --max-total-tokens 3000000 \
  --output-dir output/tinker_eval_trained
```

3) Compare summaries:

```bash
cat output/tinker_eval_base/tinker_summary.json
cat output/tinker_eval_trained/tinker_summary.json
```

Key fields to compare:
- `avg_reward`
- `completed`
- `total_tokens_used`

Optional: compute the delta directly (inside Docker):

```bash
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
  python - <<'PY'
import json
from pathlib import Path

base = json.loads(Path("output/tinker_eval_base/tinker_summary.json").read_text())
trained = json.loads(Path("output/tinker_eval_trained/tinker_summary.json").read_text())

print("base avg_reward   :", round(base.get("avg_reward", 0.0), 4))
print("trained avg_reward:", round(trained.get("avg_reward", 0.0), 4))
print("delta             :", round(trained.get("avg_reward", 0.0) - base.get("avg_reward", 0.0), 4))
print("base tokens       :", base.get("total_tokens_used"))
print("trained tokens    :", trained.get("total_tokens_used"))
PY
```

### Full Training with DeepCoder Hyperparameters (expensive)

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
| `--groups-per-batch` | `4` | Tasks per training step |
| `--max-tokens` | `24576` | Max generation tokens |
| `--num-steps` | `100` | Number of training steps |
| `--max-total-tokens` | unset | Global token budget across the run (hard stop) |
| `--limit` | unset | Max number of Design2Code tasks to load |
| `--output-dir` | `output/tinker_train` | Where training metrics + summary are written |

Practical guidance:
- Use `--max-total-tokens 3000000` to cap spend.
- Increase `--group-size` for a stronger GRPO signal (more samples per task).
- Increase `--groups-per-batch` to train on multiple tasks per step.
- Keep `--max-tokens` moderate (e.g., 1024-4096) for speed/cost control.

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

All execution paths produce structured outputs. For RL training/evaluation,
the most important reward curves come from Tinker training metrics.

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

### Tinker Training Curves (`output/tinker_train/metrics.jsonl`)

Tinker RL training writes one JSON object per training step to:

- `output/tinker_train/metrics.jsonl`

Each line contains step-level metrics including:
- `step`
- `reward/mean`, `reward/min`, `reward/max`
- `loss`
- `grad_norm`
- `tokens/total`
- `step_time_s`

Quick summary (inside Docker, never on host Python):

```bash
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
docker compose -f docker-compose.ray.yml --profile standalone run --rm ray-worker \
  python - <<'PY'
import json
from pathlib import Path

path = Path("output/tinker_train/metrics.jsonl")
rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
print("steps:", len(rows))
for r in rows[-5:]:
    print(r.get("step"), "reward_mean=", round(r.get("reward/mean", 0.0), 4))
PY
```

This gives a simple reward curve you can cite when explaining whether RL helped.

### Tinker Eval Summaries (`output/*/tinker_summary.json`)

Tinker evaluation runs (baseline vs trained) produce:
- `output/<dir>/tinker_summary.json`

This is the cleanest "did RL help?" artifact:
- Compare `avg_reward` between base and trained summaries.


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
# Build the full stack first (NEVER build individual containers)
set -a; source .env; set +a
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
  UV_HTTP_TIMEOUT=300 docker compose -f docker-compose.ray.yml --profile standalone build

# Lint suite
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  ray-worker python -m pytest tests/lint -v

# Run all tests
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock) \
docker compose -f docker-compose.ray.yml --profile standalone run --rm \
  ray-worker python -m pytest tests/ -v
```

---

## Docusaurus Documentation

We maintain a **Docusaurus-ready doc set** under `docusaurus/`. This is regenerated periodically by AI and **must stay MDX-safe**.

### What it is
- `docusaurus/docs/` — Docusaurus markdown files
- `docusaurus/sidebars.js` — sidebar structure (W8‑RL → sections)
- `docusaurus/README.md` — integration notes

### How to generate (human + AI workflow)

1) **Read the current repo** (README + specs + key code).  
2) **Regenerate `docusaurus/` docs** with the same structure and headings.  
3) **Fix MDX hazards** (`<...>` must be fenced or escaped).  
4) **Run Docusaurus lints** (Docker-only).  

We intentionally **do not** provide a script to generate docs because the generator must *understand the code and specs*.
The lint suite enforces required formatting and MDX safety.

### Run Docusaurus lints (Docker-only)

```bash
./scripts/run_docusaurus_lint.sh
```

This runs only the Docusaurus lint suite (separate from W8‑RL runtime lints) and enforces:
- No raw `<...>` outside code blocks
- Front‑matter `id`, `title`, `sidebar_position`
- Code fences have language tags
- Consistent naming (`W8‑RL`)
- “Next steps” sections
- Admonitions for critical requirements
- Sidebar capitalization and structure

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

## Troubleshooting

- **Ray not reachable**: use the scripts first; they start `ray-head` for you.
- **OpenEnv not healthy**: check Ray Serve logs in `ray-head` (`/tmp/openenv_serve.log`).
- **CDP not ready**: `android-world` must be healthy; use `curl http://localhost:9224/json/version`.
- **Slow startup**: enable AVD snapshot caching (see above).

---

## Development Guidelines

- All runtime bugs must be paired with a lint rule (see `tests/lint/`).
- No local Ray fallback allowed (must connect to cluster).
- All runs must happen inside Docker containers.
