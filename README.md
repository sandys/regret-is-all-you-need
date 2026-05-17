# W8-RL Griddly Runtime

This repository runs Griddly tasks through WootzApp/ChromiumRL inside an Android
emulator, orchestrated with Docker Compose and Ray.

The current working path is Griddly-focused:

```text
task griddly.yaml
  -> griddly-android-world running WootzApp
  -> ChromiumRL CDP reward signals
  -> Gemini eval or Tinker GRPO training
```

For generated 2D Embodied Manipulation With Inventory levels:

```text
OpenAI or human board
  -> generated task folder
  -> browser CDP validation
  -> browser CDP oracle solve
  -> browser CDP oracle replay
  -> Gemini eval through scripts/run_all_tasks.sh
  -> browser CDP learnability metrics
  -> regret_score/<model>/regret_scores.json ordered for training
  -> optional Tinker training with --regret-task-set
```

## Current Source Of Truth

Use these entrypoints for the current Griddly workflow:

| Entry point | Status | Purpose |
|-------------|--------|---------|
| `scripts/run_all_tasks.sh` | Active | Main Docker/Ray/Android orchestrator for eval and Griddly Tinker training |
| `python3 -m w8_rl.griddly.inventory_cli ...` | Active | Generate, validate, and score generated 2D embodied inventory tasks |
| `scripts/train_griddly_tinker.py` | Internal | Runs inside `griddly-ray-worker-tinker`; called by `run_all_tasks.sh --tinker` |
| `scripts/create_golden_snapshot.sh` | Active | Creates a reusable emulator quickboot snapshot for `griddly-android-world` |
| `scripts/snapshot_manager.sh` | Active | Lists, validates, imports, and exports emulator snapshots |
| `scripts/griddly_doctor.sh` | Active | Preflight check for APKs, secrets, env vars, Docker, compose, and optional CDP |
| `scripts/griddly_runtime.sh` | Active | Convenience wrapper to start, stop, inspect, and tail the standalone runtime |
| `docker-compose.ray.yml` | Active | Defines `griddly-*` services |
| `skills/griddly-2d-embodied-inventory/` | Active docs | Detailed operator docs for generated 2D Embodied Manipulation With Inventory pipeline |
| `EMBODIED_INVENTORY_LEARNABILITY_FLOW.md` | Active docs | Exact 10 OpenAI + 5 human level learnability-scoring runbook |

## Quickstart From A Clean Checkout

These commands are the shortest reliable path for a new operator. They assume:

- repo root is the current directory
- Docker daemon is running
- WootzApp APK and credentials have been copied into this repo
- Gemini/GCP credentials are valid when running policy eval
- OpenAI key is valid when generating OpenAI levels

### 1. Place Required Files

```bash
cd /data/kritagya/griddly

# Required for Android/WootzApp runtime.
ls android_world/docker_setup/apks/WootzApp-x86_64.apk

# Required for Gemini eval through Vertex/GCP.
ls secrets/gcp-service-account.json

# Required for env vars used by scripts.
test -f .env
```

Start from `.env.example`:

```bash
cp .env.example .env
```

Minimal `.env` values:

```bash
GOOGLE_APPLICATION_CREDENTIALS=/data/kritagya/griddly/secrets/gcp-service-account.json
GCP_PROJECT_ID=<gcp-project>
VERTEXAI_PROJECT=<gcp-project>
VERTEXAI_LOCATION=<gcp-region>
OPENAI_API_KEY=<openai-key>
OPENAI_MODEL=gpt-4.1-mini
TASK_GENERATION_PROVIDER=OpenAI
POLICY_EVAL_PROVIDER="Gemini via Vertex AI"
POLICY_EVAL_ALGORITHM="LLM policy rollout with browser CDP grid rewards"
TRAINING_PROVIDER=Tinker
TRAINING_ALGORITHM="GRPO with grouped rollouts and browser CDP rewards"
REGRET_SCORE_ROOT=regret_score
REGRET_SCORE_FILENAME=regret_scores.json
ORACLE_SCORE_ROOT=oracle_score
ORACLE_SCORE_FILENAME=oracle_scores.json
TINKER_API_KEY=<tinker-key>
TINKER_MODEL=Qwen/Qwen3-4B-Instruct-2507
GRIDDLY_LOG_COLOR=1
GRIDDLY_LOG_TIME=0
HOST_CDP_PORT=49224
HOST_APPIUM_PORT=14724
HOST_ANDROID_CONSOLE_PORT=15556
HOST_ANDROID_ADB_PORT=15557
HOST_VNC_PORT=6081
HOST_RAY_GCS_PORT=6389
HOST_RAY_CLIENT_PORT=10011
HOST_RAY_DASHBOARD_PORT=8275
```

`TINKER_API_KEY` is only required for real Tinker training. `OPENAI_API_KEY`
and `OPENAI_MODEL` are only required for OpenAI level generation. The create
task command logs the resolved provider/model before it calls the model. If a
host port is busy, change the matching `HOST_*` value in `.env`; do not pass
port variables inline.

### 2. Run Preflight

```bash
./scripts/griddly_doctor.sh --require-openai
```

For training, also require Tinker:

```bash
./scripts/griddly_doctor.sh --require-openai --require-tinker
```

Fix every `[ERROR]` before continuing. Warnings are allowed only when the
warning is for a feature you are not using.

### 3. Build The Docker Stack

```bash
docker compose -f docker-compose.ray.yml --profile standalone build
```

This builds the Ray worker, Tinker worker, Android/WootzApp emulator image, and
support services.

### 4. Start A Visible Runtime

Start the runtime:

```bash
./scripts/griddly_runtime.sh start
```

Open the visible browser at the `HOST_VNC_PORT` value from `.env`. With the
default `.env.example` values:

```text
http://localhost:6081
```

Verify WootzApp CDP:

```bash
./scripts/griddly_runtime.sh doctor
```

Expected identity:

```text
Android-Package: com.wootzapp.web
Browser: Chrome/127...
```

### 5. Run One Existing 2D Embodied Manipulation With Inventory Eval

This is the simplest real Gemini eval path. It builds the stack if needed,
starts Ray and Android, pushes `tasks/2D_Embodied_Manipulation_With_Inventory/griddly.yaml`, runs
Gemini, and writes output under `output/`.

```bash
KEEP_STACK=1 \
./scripts/run_all_tasks.sh \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --model gemini-2.5-pro \
  --visible
```

`KEEP_STACK=1` keeps Ray and Android running after eval, which is useful for
CDP scoring and debugging.

### 6. Generate A Human Level

```bash
python3 -m w8_rl.griddly.inventory_cli human \
  --name easy_push_line \
  --description "Short solvable 2D Embodied Manipulation With Inventory board" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

The command prints the created task id. Generated task folders are written to:

```text
tasks/2D_Embodied_Manipulation_With_Inventory/<mode>_<timestamp>
```

### 7. Generate OpenAI Levels

```bash
python3 -m w8_rl.griddly.inventory_cli openai \
  --count 3
```

List generated task ids:

```bash
python3 - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_generation.json").read_text())
for item in data["accepted"]:
    print(item["task_id"])
if data["rejected"]:
    print(f"rejected={len(data['rejected'])}")
PY
```

### 8. Score Generated Levels

The score command does this for each task:

1. validates the grid through browser CDP
2. asks browser CDP for an oracle plan
3. replays the oracle through browser CDP to get oracle reward
4. runs Gemini eval through `scripts/run_all_tasks.sh`
5. computes policy ratio, learnability, and regret score
6. writes the run JSON
7. updates `REGRET_SCORE_ROOT/<model>/REGRET_SCORE_FILENAME`
8. updates `ORACLE_SCORE_ROOT/ORACLE_SCORE_FILENAME`

Run scoring:

```bash
OUT="generated_tasks/2D_Embodied_Manipulation_With_Inventory/full_pipeline_scores_$(date +%Y%m%d_%H%M%S).json"
python3 - <<'PY' > /tmp/2d_embodied_inventory_tasks.txt
import json
from pathlib import Path
data = json.loads(Path("generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_generation.json").read_text())
for item in data["accepted"]:
    print(item["task_id"])
PY

VISIBLE=1 \
WEB_VNC=true \
KEEP_STACK=1 \
python3 -m w8_rl.griddly.inventory_cli score \
  --task-list-file /tmp/2d_embodied_inventory_tasks.txt \
  --model gemini-2.5-pro \
  --output-json "$OUT"

cp "$OUT" generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
```

Inspect scores:

```bash
cat generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json | python3 -m json.tool
cat regret_score/gemini-2.5-pro/regret_scores.json | python3 -m json.tool
cat oracle_score/oracle_scores.json | python3 -m json.tool
```

Important fields:

| Field | Meaning |
|-------|---------|
| `discarded` | `true` when validation/oracle failed and policy eval was skipped |
| `oracle_reward` | Browser CDP reward from oracle replay |
| `policy_reward` | Gemini policy reward parsed from eval output |
| `regret_score` | `oracle_reward - policy_reward` |
| `policy_ratio` | `policy_reward / oracle_reward`, clipped to `[0, 1]` |
| `learnability` | `4 * policy_ratio * (1 - policy_ratio)` |
| `training_rank` | Position in the persistent training-order file |

The persistent regret file is merged across repeated scoring calls for the same
model and sorted for training: highest `learnability` first, then lowest
`regret_score`, with unscored tasks last.
The persistent oracle file is shared across models and merged by `task_id` so it
keeps every oracle score observed across scoring runs.

### 9. Run Tests

```bash
python3 -m pytest \
  tests/griddly/test_embodied_inventory_levels.py \
  tests/lint/test_griddly_embodied_inventory_artifacts.py \
  tests/lint/test_lint_coverage.py \
  -q
```

Docker version:

```bash
docker compose -f docker-compose.ray.yml --profile standalone run --rm --no-deps -T \
  --user root \
  griddly-ray-worker \
  python3 -m pytest \
    tests/griddly/test_embodied_inventory_levels.py \
    tests/lint/test_griddly_embodied_inventory_artifacts.py \
    tests/lint/test_lint_coverage.py \
    -q
```

### 10. Stop Runtime

```bash
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans
```

## Current Services

The standalone runtime uses:

| Service | Container | Role |
|---------|-----------|------|
| `griddly-ray-head` | `griddly-ray-head` | Ray head and dashboard |
| `griddly-ray-worker` | `griddly-ray-worker` | Eval worker for `w8-rl execute` |
| `griddly-ray-worker-tinker` | `griddly-ray-worker-tinker` | Tinker/GRPO training worker |
| `griddly-android-world` | `griddly-android-world` | Android emulator + WootzApp + CDP |
| `griddly-android-world-1` | `griddly-android-world-1` | Optional second Android emulator |
| `griddly-clip-server` | `griddly-clip-server` | Optional CLIP server, not required for basic Griddly eval |

Default ports:

| Port | Meaning |
|------|---------|
| `49224` | CDP |
| `6081` | noVNC when `--visible` or `WEB_VNC=true` is used |
| `8275` | Ray dashboard |
| `6379` | Ray GCS |
| `10001` | Ray client |

When defaults collide, edit host ports in `.env`:

```bash
HOST_CDP_PORT=49224
HOST_APPIUM_PORT=14724
HOST_ANDROID_CONSOLE_PORT=15556
HOST_ANDROID_ADB_PORT=15557
HOST_VNC_PORT=6081
HOST_RAY_GCS_PORT=6389
HOST_RAY_CLIENT_PORT=10011
HOST_RAY_DASHBOARD_PORT=8275
```

## Prerequisites

Required files:

```bash
ls android_world/docker_setup/apks/WootzApp-x86_64.apk
ls secrets/gcp-service-account.json
test -f .env
```

Common `.env` values are listed in `.env.example`. Keep credentials and host
ports there:

```bash
GOOGLE_APPLICATION_CREDENTIALS=/data/kritagya/griddly/secrets/gcp-service-account.json
GCP_PROJECT_ID=<gcp-project>
VERTEXAI_PROJECT=<gcp-project>
VERTEXAI_LOCATION=<gcp-region>
OPENAI_API_KEY=<openai-key>
TINKER_API_KEY=<tinker-key>
TINKER_MODEL=Qwen/Qwen3-4B-Instruct-2507
HOST_CDP_PORT=49224
HOST_APPIUM_PORT=14724
HOST_ANDROID_CONSOLE_PORT=15556
HOST_ANDROID_ADB_PORT=15557
HOST_VNC_PORT=6081
HOST_RAY_GCS_PORT=6389
HOST_RAY_CLIENT_PORT=10011
HOST_RAY_DASHBOARD_PORT=8275
```

The Griddly scripts load `.env` automatically.

## Browser Build Flow

Use this when Chromium CDP code or WootzApp changes.

Build the Android APK:

```bash
cd /data/kritagya/wootzapp-cdp/chromium/src
autoninja -C out/Release_x64 chrome_public_apk
```

Copy the browser into the Android runtime image context:

```bash
cd /data/kritagya/griddly
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp.apk
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp-x86_64.apk
sha256sum \
  /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp-x86_64.apk
```

All three hashes should match.

## Docker And Emulator Flow

For eval and training, build the full stack. This is what
`scripts/run_all_tasks.sh` does internally before every eval/training run:

```bash
cd /data/kritagya/griddly
docker compose -f docker-compose.ray.yml --profile standalone build
```

After a browser/APK change, the minimum image that must rebuild is the Android
emulator image:

```bash
docker compose -f docker-compose.ray.yml --profile standalone build griddly-android-world
```

For a full clean rebuild:

```bash
docker compose -f docker-compose.ray.yml --profile standalone build --no-cache
```

Start a headless standalone runtime:

```bash
docker compose -f docker-compose.ray.yml --profile standalone up -d \
  griddly-ray-head griddly-android-world
```

Start a visible standalone runtime:

```bash
./scripts/griddly_runtime.sh start
```

If another emulator is already occupying a default port, edit the matching
`HOST_*` value in `.env`, then rerun the same command.

Stop the standalone runtime:

```bash
./scripts/griddly_runtime.sh stop
```

Verify:

```bash
./scripts/griddly_runtime.sh status
```

Expected CDP identity:

```text
Android-Package: com.wootzapp.web
Browser: Chrome/127...
```

Visible browser with the default `.env.example` port:

```text
http://localhost:6081
```

The active local stack reads these URLs from `.env`:

```text
CDP: http://localhost:<HOST_CDP_PORT>
noVNC: http://localhost:<HOST_VNC_PORT>
Ray dashboard: http://localhost:<HOST_RAY_DASHBOARD_PORT>
```

CDP reported `Android-Package: com.wootzapp.web` and `Browser: Chrome/127...`.

## Snapshot Flow

The emulator uses AVD snapshots for faster boots. The default snapshot name in
`docker-compose.ray.yml` is `w8rl_golden`.

List available snapshots:

```bash
./scripts/snapshot_manager.sh list
```

Validate a snapshot:

```bash
./scripts/snapshot_manager.sh validate w8rl_golden
```

Create or refresh a golden snapshot. This command wipes emulator data, starts
`griddly-android-world`, waits for WootzApp to install, saves the snapshot, and
then stops the container:

```bash
./scripts/create_golden_snapshot.sh w8rl_golden
```

Export a snapshot:

```bash
mkdir -p snapshots
./scripts/snapshot_manager.sh export w8rl_golden snapshots/w8rl_golden.tar.gz
```

Import a snapshot into a running `griddly-android-world` container:

```bash
./scripts/snapshot_manager.sh import snapshots/w8rl_golden.tar.gz w8rl_golden
```

Use a snapshot for eval/training:

```bash
EMULATOR_SNAPSHOT_NAME=w8rl_golden \
./scripts/run_all_tasks.sh \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --model gemini-2.5-pro \
  --avd-rehydrate
```

Import an external snapshot as part of an eval/training run:

```bash
./scripts/run_all_tasks.sh \
  --snapshot snapshots/w8rl_golden.tar.gz \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --model gemini-2.5-pro
```

Force a cold boot instead of using snapshots:

```bash
./scripts/run_all_tasks.sh \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --model gemini-2.5-pro \
  --avd-cold-boot
```

## Eval Flow

The main eval command is `scripts/run_all_tasks.sh`. It:

1. checks Docker and Gemini credentials
2. removes stale Griddly containers
3. checks host ports
4. builds the full Docker stack
5. starts `griddly-ray-head`
6. verifies Gemini in the worker container
7. starts `griddly-android-world`
8. pushes `tasks/<task_id>/griddly.yaml` when present
9. runs `w8-rl execute --task <task_id>` in `griddly-ray-worker`
10. cleans up unless `KEEP_STACK=1`

Run one task with Gemini:

```bash
KEEP_STACK=1 \
./scripts/run_all_tasks.sh \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --model gemini-2.5-pro \
  --visible
```

To run on alternate visible/CDP ports, edit the `HOST_*` values in `.env`, then
run the same command:

```bash
KEEP_STACK=1 \
./scripts/run_all_tasks.sh \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --model gemini-2.5-pro \
  --visible
```

Visible URL uses `HOST_VNC_PORT` from `.env`. With default values:

```text
http://localhost:6081
```

Run a small batch:

```bash
./scripts/run_all_tasks.sh --limit 3 --model gemini-2.5-pro
```

Outputs are written under:

```text
output/<task_id>/<timestamp>/
```

## Generated 2D Embodied Manipulation With Inventory Flow

For the exact "10 OpenAI levels + 5 human levels + final regret JSON"
operator runbook, use:

```text
EMBODIED_INVENTORY_LEARNABILITY_FLOW.md
```

Detailed docs live in:

```text
skills/griddly-2d-embodied-inventory/
```

Generate OpenAI levels:

```bash
python3 -m w8_rl.griddly.inventory_cli openai \
  --count 3
```

Generate one human level:

```bash
python3 -m w8_rl.griddly.inventory_cli human \
  --name easy_push_line \
  --description "Short solvable 2D Embodied Manipulation With Inventory board" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

Validate a generated task through browser CDP:

```bash
python3 -m w8_rl.griddly.inventory_cli validate \
  --task-dir "tasks/2D_Embodied_Manipulation_With_Inventory/human_<timestamp>"
```

Score generated tasks with browser oracle plus Gemini policy eval:

The score command expects a reachable browser CDP endpoint before it starts
validation and oracle planning. If no stack is already running, start one first:

```bash
./scripts/griddly_runtime.sh start
./scripts/griddly_runtime.sh status
```

```bash
OUT="generated_tasks/2D_Embodied_Manipulation_With_Inventory/full_pipeline_scores_$(date +%Y%m%d_%H%M%S).json"
python3 - <<'PY' > /tmp/2d_embodied_inventory_tasks.txt
import json
from pathlib import Path
data = json.loads(Path("generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_generation.json").read_text())
for item in data["accepted"]:
    print(item["task_id"])
PY

VISIBLE=1 \
WEB_VNC=true \
KEEP_STACK=1 \
python3 -m w8_rl.griddly.inventory_cli score \
  --task-list-file /tmp/2d_embodied_inventory_tasks.txt \
  --model gemini-2.5-pro \
  --output-json "$OUT"

cp "$OUT" generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
```

Every score run also updates:

```text
regret_score/<model>/regret_scores.json
oracle_score/oracle_scores.json
```

For `--model gemini-2.5-pro`, the persistent training-order file is:

```text
regret_score/gemini-2.5-pro/regret_scores.json
```

Scoring order:

```text
ChromiumRL.validateGridLevel
ChromiumRL.solveGridOracle
ChromiumRL.computeGridReward during oracle replay
scripts/run_all_tasks.sh --task <task_id> --model gemini-2.5-pro
ChromiumRL.computeLevelMetrics for policy ratio and learnability
regret_score = oracle_reward - policy_reward
```

If browser oracle fails, the task is discarded before Gemini policy eval.

Inspect latest scores:

```bash
cat generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json | python3 -m json.tool
cat regret_score/gemini-2.5-pro/regret_scores.json | python3 -m json.tool
cat oracle_score/oracle_scores.json | python3 -m json.tool
```

## Training Flow

The active Griddly training command is:

```bash
./scripts/run_all_tasks.sh --tinker ...
```

It:

1. skips Gemini credential verification
2. builds the full Docker stack
3. starts `griddly-ray-head`
4. starts `griddly-android-world`
5. pushes task `griddly.yaml` when `--task` is set
6. runs `scripts/train_griddly_tinker.py` inside `griddly-ray-worker-tinker`

Smoke training with stub policy:

```bash
KEEP_STACK=1 \
./scripts/run_all_tasks.sh \
  --tinker \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --policy stub \
  --num-steps 1 \
  --group-size 1 \
  --groups-per-batch 1 \
  --max-steps 20 \
  --output-dir output/griddly_train_stub \
  --visible
```

Real Tinker training:

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --num-steps 50 \
  --group-size 2 \
  --groups-per-batch 1 \
  --learning-rate 4e-5 \
  --lora-rank 32 \
  --max-tokens 2048 \
  --max-steps 40 \
  --output-dir output/griddly_train
```

Train on the persistent regret task set, preserving the order from
`regret_scores.json`. Rows marked `discarded` or missing `learnability` are
skipped before training:

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --regret-task-set regret_score/gemini-2.5-pro/regret_scores.json \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --num-steps 50 \
  --group-size 2 \
  --groups-per-batch 1 \
  --learning-rate 4e-5 \
  --lora-rank 32 \
  --max-tokens 2048 \
  --max-steps 40 \
  --output-dir output/griddly_train_regret_set
```

Curriculum training:

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task 2D_Embodied_Manipulation_With_Inventory \
  --curriculum single_progressive \
  --iterations-per-stage 5 \
  --max-levels 5 \
  --group-size 2 \
  --groups-per-batch 1 \
  --max-steps 20 \
  --max-steps-increase 10 \
  --output-dir output/griddly_curriculum
```

Random curriculum baseline:

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --curriculum random \
  --limit 5 \
  --num-steps 50 \
  --output-dir output/griddly_random_baseline
```

Training outputs:

```text
output/griddly_train/metrics.jsonl
output/griddly_train/curriculum_schedule.json
```

Watch metrics:

```bash
tail -f output/griddly_train/metrics.jsonl
```

## Verification Commands

Run the full setup preflight:

```bash
./scripts/griddly_doctor.sh --require-openai
```

Run preflight against a live CDP endpoint:

```bash
./scripts/griddly_doctor.sh --check-cdp
```

Check active containers:

```bash
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' | rg 'griddly|NAMES'
```

Check compose services:

```bash
./scripts/griddly_runtime.sh status
```

Check CDP through the configured runtime status:

```bash
./scripts/griddly_runtime.sh status
```

Check Ray:

```bash
docker exec griddly-ray-head ray status
```

Check snapshots:

```bash
./scripts/snapshot_manager.sh list
./scripts/snapshot_manager.sh validate w8rl_golden
```

Check script syntax and compose config:

```bash
bash -n \
  scripts/run_all_tasks.sh \
  scripts/snapshot_manager.sh \
  scripts/create_golden_snapshot.sh

docker compose -f docker-compose.ray.yml --profile standalone config --quiet
docker compose -f docker-compose.ray.yml --profile standalone config --services
```

Check worker images without starting a real eval/training job:

```bash
docker compose -f docker-compose.ray.yml --profile standalone run --rm --no-deps -T \
  --user root \
  griddly-ray-worker \
  python3 -c "import w8_rl; print('worker import ok')"

docker compose -f docker-compose.ray.yml --profile standalone run --rm --no-deps -T \
  --user root \
  griddly-ray-worker-tinker \
  python3 /home/ray/app/scripts/train_griddly_tinker.py --help
```

Run the focused 2D Embodied Manipulation With Inventory generation/scoring tests in Docker:

```bash
docker compose -f docker-compose.ray.yml --profile standalone run --rm --no-deps -T \
  --user root \
  griddly-ray-worker \
  python3 -m pytest \
    tests/griddly/test_embodied_inventory_levels.py \
    tests/lint/test_griddly_embodied_inventory_artifacts.py \
    tests/lint/test_lint_coverage.py \
    -q
```

Run a Python import smoke check on the host:

```bash
python3 -m py_compile \
  w8_rl/browser/cdp_client.py \
  w8_rl/griddly/embodied_inventory_levels.py \
  w8_rl/griddly/inventory_cli.py \
  w8_rl/rewards/chromiumrl.py
```

## Script Inventory

| Script | Current role |
|--------|--------------|
| `scripts/griddly_doctor.sh` | Preflight checker for local setup, Docker, compose config, env vars, and optional CDP |
| `scripts/griddly_runtime.sh` | Starts, stops, restarts, checks, and tails the standalone Griddly runtime |
| `scripts/run_all_tasks.sh` | Primary active eval/training orchestrator |
| `scripts/run_griddly.sh` | Thin convenience wrapper around `run_all_tasks.sh --task` |
| `scripts/train_griddly_tinker.py` | Internal Griddly GRPO trainer, run inside Docker by `run_all_tasks.sh --tinker` |
| `scripts/create_golden_snapshot.sh` | Active snapshot creation helper for `griddly-android-world` |
| `scripts/snapshot_manager.sh` | Active snapshot list/validate/import/export helper |
| `scripts/play_griddly_openspiel.py` | Experimental OpenSpiel integration |
| `scripts/validate_canary.py` | Canary diagnostics |
| `scripts/validate_throughput.py` | Throughput diagnostics |
| `scripts/run_lint.sh` | Docker lint helper using `griddly-ray-worker` |
| `scripts/run_docusaurus_lint.sh` | Docker Docusaurus lint helper using `griddly-ray-worker` |
| `scripts/train.sh` | Generic Tinker helper for non-Griddly task directories |
| `scripts/run_design2code_tinker.sh` | Design2Code Tinker compatibility helper |
| `scripts/run_design2code_openenv.sh` | Design2Code OpenEnv compatibility helper |

## Troubleshooting

### Port Already In Use

Use alternate host ports by editing `.env`, then rerun the same command:

```bash
./scripts/run_all_tasks.sh --task 2D_Embodied_Manipulation_With_Inventory --model gemini-2.5-pro --visible
```

Or stop stale containers:

```bash
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans
docker ps -a --filter "name=griddly" -q | xargs -r docker rm -f
```

### CDP Does Not Respond

Check logs:

```bash
docker logs griddly-android-world --tail 100
```

Restart the standalone runtime:

```bash
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans
./scripts/run_all_tasks.sh --task 2D_Embodied_Manipulation_With_Inventory --model gemini-2.5-pro --visible
```

### noVNC Shows The Wrong Page

Trust CDP readiness first:

```bash
./scripts/griddly_runtime.sh status
```

Then confirm the task YAML was pushed:

```bash
docker exec griddly-android-world adb -s emulator-5554 shell \
  ls -l /storage/emulated/0/Android/data/com.wootzapp.web/files/griddly/
```

### Generated Task Has `oracle_planner_failed`

The board is structurally valid but no browser oracle solution was found. This
usually means intermediate products can be made but cannot be pushed together
into the final meal `m`. Discard the level or regenerate it with more open floor
and clearer push lines.

### Docker Image Uses Old Browser

Rebuild the APK, copy it into both APK names, rebuild Docker, then recreate the
runtime:

```bash
cd /data/kritagya/wootzapp-cdp/chromium/src
autoninja -C out/Release_x64 chrome_public_apk

cd /data/kritagya/griddly
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp.apk
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp-x86_64.apk
docker compose -f docker-compose.ray.yml --profile standalone build
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans
```

## Reference Docs

| Path | Purpose |
|------|---------|
| `tasks/README.md` | Task directory contract and validation commands |
| `generated_tasks/2D_Embodied_Manipulation_With_Inventory/README.md` | Generated 2D embodied inventory manifest and scoring output guide |
| `skills/griddly-2d-embodied-inventory/README.md` | Human-facing generated 2D Embodied Manipulation With Inventory guide |
| `skills/griddly-2d-embodied-inventory/workflows.md` | Detailed command recipes |
| `skills/griddly-2d-embodied-inventory/browser-oracle-and-rewards.md` | Browser CDP oracle/reward details |
| `CURRICULUM_COMMANDS.md` | Older curriculum command notes |
| `CURRICULUM_TRAINING.md` | Older curriculum training notes |
| `TINKER.md` | Tinker design notes |
