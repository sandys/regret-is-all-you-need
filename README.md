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

For generated CookMePasta levels:

```text
OpenAI or human board
  -> generated task folder
  -> browser CDP validation
  -> browser CDP oracle solve
  -> Gemini eval through scripts/run_all_tasks.sh
  -> browser CDP oracle replay
  -> browser CDP learnability metrics
  -> sorted score JSON
```

## Current Source Of Truth

Use these entrypoints for the current Griddly workflow:

| Entry point | Status | Purpose |
|-------------|--------|---------|
| `scripts/run_all_tasks.sh` | Active | Main Docker/Ray/Android orchestrator for eval and Griddly Tinker training |
| `python3 -m w8_rl.griddly.cookmepasta_cli ...` | Active | Generate, validate, and score generated CookMePasta tasks |
| `scripts/train_griddly_tinker.py` | Internal | Runs inside `griddly-ray-worker-tinker`; called by `run_all_tasks.sh --tinker` |
| `scripts/create_golden_snapshot.sh` | Active | Creates a reusable emulator quickboot snapshot for `griddly-android-world` |
| `scripts/snapshot_manager.sh` | Active | Lists, validates, imports, and exports emulator snapshots |
| `scripts/griddly_doctor.sh` | Active | Preflight check for APKs, secrets, env vars, Docker, compose, and optional CDP |
| `scripts/griddly_runtime.sh` | Active | Convenience wrapper to start, stop, inspect, and tail the standalone runtime |
| `docker-compose.ray.yml` | Active | Defines `griddly-*` services |
| `skills/griddly-cookmepasta/` | Active docs | Detailed operator docs for generated CookMePasta pipeline |
| `COOKMEPASTA_LEARNABILITY_FLOW.md` | Active docs | Exact 10 OpenAI + 5 human level learnability-scoring runbook |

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

Minimal `.env`:

```bash
GOOGLE_APPLICATION_CREDENTIALS=/data/kritagya/griddly/secrets/gcp-service-account.json
GCP_PROJECT_ID=<gcp-project>
VERTEXAI_PROJECT=<gcp-project>
VERTEXAI_LOCATION=<gcp-region>
OPENAI_API_KEY=<openai-key>
TINKER_API_KEY=<tinker-key>
TINKER_MODEL=Qwen/Qwen3-4B-Instruct-2507
```

`TINKER_API_KEY` is only required for real Tinker training. `OPENAI_API_KEY`
is only required for OpenAI level generation.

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

Use alternate host ports to avoid conflicts with other local emulators:

```bash
HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
WEB_VNC=true \
./scripts/griddly_runtime.sh start
```

Open the visible browser at:

```text
http://localhost:6081
```

Verify WootzApp CDP:

```bash
HOST_CDP_PORT=49224 ./scripts/griddly_runtime.sh doctor
```

Expected identity:

```text
Android-Package: com.wootzapp.web
Browser: Chrome/127...
```

### 5. Run One Existing CookMePasta Eval

This is the simplest real Gemini eval path. It builds the stack if needed,
starts Ray and Android, pushes `tasks/griddly_cookmepasta/griddly.yaml`, runs
Gemini, and writes output under `output/`.

```bash
HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
KEEP_STACK=1 \
./scripts/run_all_tasks.sh \
  --task griddly_cookmepasta \
  --model gemini-2.5-pro \
  --visible
```

`KEEP_STACK=1` keeps Ray and Android running after eval, which is useful for
CDP scoring and debugging.

### 6. Generate A Human Level

```bash
python3 -m w8_rl.griddly.cookmepasta_cli human \
  --name easy_push_line \
  --description "Short solvable CookMePasta board" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

The command prints the created task id. Generated task folders are written to:

```text
tasks/cookmepasta_*
```

### 7. Generate OpenAI Levels

```bash
python3 -m w8_rl.griddly.cookmepasta_cli openai \
  --count 3 \
  --model "${OPENAI_MODEL:-gpt-4.1-mini}"
```

List generated task ids:

```bash
python3 - <<'PY'
import json
from pathlib import Path
data = json.loads(Path("generated_tasks/cookmepasta/latest_generation.json").read_text())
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
3. runs Gemini eval through `scripts/run_all_tasks.sh`
4. replays the oracle through browser CDP to get oracle reward
5. computes policy ratio and learnability through browser CDP
6. writes sorted JSON

Run scoring:

```bash
OUT="generated_tasks/cookmepasta/full_pipeline_scores_$(date +%Y%m%d_%H%M%S).json"

HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
VISIBLE=1 \
WEB_VNC=true \
KEEP_STACK=1 \
python3 -m w8_rl.griddly.cookmepasta_cli score \
  --task-id <generated_task_id> \
  --model gemini-2.5-pro \
  --cdp-url ws://localhost:49224 \
  --output-json "$OUT"

cp "$OUT" generated_tasks/cookmepasta/latest_scores.json
```

Inspect scores:

```bash
cat generated_tasks/cookmepasta/latest_scores.json | python3 -m json.tool
```

Important fields:

| Field | Meaning |
|-------|---------|
| `discarded` | `true` when validation/oracle failed and policy eval was skipped |
| `oracle_reward` | Browser CDP reward from oracle replay |
| `policy_reward` | Gemini policy reward parsed from eval output |
| `policy_ratio` | `policy_reward / oracle_reward`, clipped to `[0, 1]` |
| `learnability` | `4 * policy_ratio * (1 - policy_ratio)` |

### 9. Run Tests

```bash
python3 -m pytest \
  tests/griddly/test_cookmepasta_levels.py \
  tests/lint/test_griddly_cookmepasta_artifacts.py \
  tests/lint/test_lint_coverage.py \
  -q
```

Docker version:

```bash
docker compose -f docker-compose.ray.yml --profile standalone run --rm --no-deps -T \
  --user root \
  griddly-ray-worker \
  python3 -m pytest \
    tests/griddly/test_cookmepasta_levels.py \
    tests/lint/test_griddly_cookmepasta_artifacts.py \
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
| `9224` | CDP |
| `6080` | noVNC when `--visible` or `WEB_VNC=true` is used |
| `8265` | Ray dashboard |
| `6379` | Ray GCS |
| `10001` | Ray client |

When defaults collide, override host ports:

```bash
HOST_CDP_PORT=49224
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

Common `.env` values:

```bash
GOOGLE_APPLICATION_CREDENTIALS=/data/kritagya/griddly/secrets/gcp-service-account.json
GCP_PROJECT_ID=<gcp-project>
VERTEXAI_PROJECT=<gcp-project>
VERTEXAI_LOCATION=<gcp-region>
OPENAI_API_KEY=<openai-key>
TINKER_API_KEY=<tinker-key>
TINKER_MODEL=Qwen/Qwen3-4B-Instruct-2507
```

Load env vars before direct commands:

```bash
set -a
. ./.env
set +a
```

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
set -a
. ./.env
set +a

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

Start a visible standalone runtime. This is the form to use when another
emulator is already occupying default ports:

```bash
HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
WEB_VNC=true \
./scripts/griddly_runtime.sh start
```

Stop the standalone runtime:

```bash
./scripts/griddly_runtime.sh stop
```

Verify:

```bash
curl -fsS http://localhost:49224/json/version | python3 -m json.tool
HOST_CDP_PORT=49224 ./scripts/griddly_runtime.sh status
```

Expected CDP identity:

```text
Android-Package: com.wootzapp.web
Browser: Chrome/127...
```

Visible browser:

```text
http://localhost:6081
```

The active local stack was tested with:

```text
CDP: http://localhost:49224
noVNC: http://localhost:6081
Ray dashboard: http://localhost:8275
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
  --task griddly_cookmepasta \
  --model gemini-2.5-pro \
  --avd-rehydrate
```

Import an external snapshot as part of an eval/training run:

```bash
./scripts/run_all_tasks.sh \
  --snapshot snapshots/w8rl_golden.tar.gz \
  --task griddly_cookmepasta \
  --model gemini-2.5-pro
```

Force a cold boot instead of using snapshots:

```bash
./scripts/run_all_tasks.sh \
  --task griddly_cookmepasta \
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
set -a
. ./.env
set +a

KEEP_STACK=1 \
./scripts/run_all_tasks.sh \
  --task griddly_cookmepasta \
  --model gemini-2.5-pro \
  --visible
```

Run on alternate visible/CDP ports:

```bash
HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
KEEP_STACK=1 \
./scripts/run_all_tasks.sh \
  --task griddly_cookmepasta \
  --model gemini-2.5-pro \
  --visible
```

Visible URL for the command above:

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

## Generated CookMePasta Flow

For the exact "10 OpenAI levels + 5 human levels + final learnability JSON"
operator runbook, use:

```text
COOKMEPASTA_LEARNABILITY_FLOW.md
```

Detailed docs live in:

```text
skills/griddly-cookmepasta/
```

Generate OpenAI levels:

```bash
set -a
. ./.env
set +a

python3 -m w8_rl.griddly.cookmepasta_cli openai \
  --count 3 \
  --model "${OPENAI_MODEL:-gpt-4.1-mini}"
```

Generate one human level:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli human \
  --name easy_push_line \
  --description "Short solvable CookMePasta board" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

Validate a generated task through browser CDP:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli validate \
  --task-dir tasks/<task_id> \
  --cdp-url ws://localhost:49224
```

Score generated tasks with browser oracle plus Gemini policy eval:

The score command expects a reachable browser CDP endpoint before it starts
validation and oracle planning. If no stack is already running, start one first:

```bash
HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
WEB_VNC=true \
docker compose -f docker-compose.ray.yml --profile standalone up -d --force-recreate \
  griddly-ray-head griddly-android-world
```

```bash
OUT="generated_tasks/cookmepasta/full_pipeline_scores_$(date +%Y%m%d_%H%M%S).json"

HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
VISIBLE=1 \
WEB_VNC=true \
KEEP_STACK=1 \
python3 -m w8_rl.griddly.cookmepasta_cli score \
  --task-id <task_id_1> \
  --task-id <task_id_2> \
  --model gemini-2.5-pro \
  --cdp-url ws://localhost:49224 \
  --output-json "$OUT"

cp "$OUT" generated_tasks/cookmepasta/latest_scores.json
```

Scoring order:

```text
ChromiumRL.validateGridLevel
ChromiumRL.solveGridOracle
scripts/run_all_tasks.sh --task <task_id> --model gemini-2.5-pro
ChromiumRL.computeGridReward during oracle replay
ChromiumRL.computeLevelMetrics for policy ratio and learnability
```

If browser oracle fails, the task is discarded before Gemini policy eval.

Inspect latest scores:

```bash
cat generated_tasks/cookmepasta/latest_scores.json | python3 -m json.tool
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
  --task griddly_cookmepasta \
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
set -a
. ./.env
set +a

./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_cookmepasta \
  --model "${TINKER_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
  --num-steps 50 \
  --group-size 2 \
  --groups-per-batch 1 \
  --learning-rate 4e-5 \
  --lora-rank 32 \
  --max-tokens 2048 \
  --max-steps 40 \
  --output-dir output/griddly_train
```

Curriculum training:

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task griddly_cookmepasta \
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
./scripts/griddly_doctor.sh --check-cdp --cdp-url http://localhost:49224
```

Check active containers:

```bash
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' | rg 'griddly|NAMES'
```

Check compose services:

```bash
./scripts/griddly_runtime.sh status
```

Check CDP:

```bash
curl -fsS http://localhost:9224/json/version | python3 -m json.tool
```

Check alternate CDP port:

```bash
curl -fsS http://localhost:49224/json/version | python3 -m json.tool
```

Check Ray:

```bash
docker exec griddly-ray-head ray status
curl -fsS "http://localhost:${HOST_RAY_DASHBOARD_PORT:-8265}/api/version"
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

Run the focused CookMePasta generation/scoring tests in Docker:

```bash
docker compose -f docker-compose.ray.yml --profile standalone run --rm --no-deps -T \
  --user root \
  griddly-ray-worker \
  python3 -m pytest \
    tests/griddly/test_cookmepasta_levels.py \
    tests/lint/test_griddly_cookmepasta_artifacts.py \
    tests/lint/test_lint_coverage.py \
    -q
```

Run a Python import smoke check on the host:

```bash
python3 -m py_compile \
  w8_rl/browser/cdp_client.py \
  w8_rl/griddly/cookmepasta_levels.py \
  w8_rl/griddly/cookmepasta_cli.py \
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

Use alternate host ports:

```bash
HOST_CDP_PORT=49224 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
./scripts/run_all_tasks.sh --task griddly_cookmepasta --model gemini-2.5-pro --visible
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
./scripts/run_all_tasks.sh --task griddly_cookmepasta --model gemini-2.5-pro --visible
```

### noVNC Shows The Wrong Page

Trust CDP readiness first:

```bash
curl -fsS http://localhost:49224/json/version | python3 -m json.tool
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
| `generated_tasks/cookmepasta/README.md` | Generated CookMePasta manifest and scoring output guide |
| `skills/griddly-cookmepasta/README.md` | Human-facing generated CookMePasta guide |
| `skills/griddly-cookmepasta/workflows.md` | Detailed command recipes |
| `skills/griddly-cookmepasta/browser-oracle-and-rewards.md` | Browser CDP oracle/reward details |
| `CURRICULUM_COMMANDS.md` | Older curriculum command notes |
| `CURRICULUM_TRAINING.md` | Older curriculum training notes |
| `TINKER.md` | Tinker design notes |
