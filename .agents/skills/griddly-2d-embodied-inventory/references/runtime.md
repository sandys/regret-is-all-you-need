# Runtime, Eval, And Training

Use this for Docker, Android/WootzApp, CDP, eval, and training commands.

## Docker Daemon

Linux systemd:

```bash
sudo systemctl start docker
docker info
```

Linux service:

```bash
sudo service docker start
docker info
```

Docker Desktop: start Docker Desktop, then run `docker info`.

## Required Files

```text
.env
secrets/gcp-service-account.json
android_world/docker_setup/apks/WootzApp-x86_64.apk
```

Run:

```bash
./scripts/griddly_doctor.sh --require-openai
```

## Browser APK Build

Use only when Chromium/WootzApp CDP code changed:

```bash
cd /data/kritagya/wootzapp-cdp/chromium/src
autoninja -C out/Release_x64 chrome_public_apk

cd /data/kritagya/griddly
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp.apk
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp-x86_64.apk
```

## Build Docker Stack

```bash
docker compose -f docker-compose.ray.yml --profile standalone build
```

For a full clean rebuild:

```bash
docker compose -f docker-compose.ray.yml --profile standalone build --no-cache
```

## Runtime

Start:

```bash
./scripts/griddly_runtime.sh start
```

Status:

```bash
./scripts/griddly_runtime.sh status
```

Logs:

```bash
./scripts/griddly_runtime.sh logs
```

Stop:

```bash
./scripts/griddly_runtime.sh stop
```

Default URLs:

```text
noVNC: http://localhost:6081
CDP: http://localhost:49224/json/version
Ray dashboard: http://localhost:8275
```

## Eval

Base 2D Embodied Manipulation With Inventory eval:

```bash
./scripts/run_all_tasks.sh --task 2D_Embodied_Manipulation_With_Inventory --model gemini-2.5-pro --visible
```

Keep runtime open after eval:

```bash
KEEP_STACK=1 ./scripts/run_all_tasks.sh --task 2D_Embodied_Manipulation_With_Inventory --model gemini-2.5-pro --visible
```

Eval does:

1. checks Docker and Gemini credentials
2. cleans stale Griddly containers
3. checks host ports
4. builds Docker stack
5. starts `griddly-ray-head`
6. verifies Gemini inside `griddly-ray-worker`
7. starts `griddly-android-world`
8. pushes task `griddly.yaml`
9. runs `w8-rl execute --task <task_id>`

## Training

Stub smoke training:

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

Real Tinker training requires `TINKER_API_KEY`:

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --task 2D_Embodied_Manipulation_With_Inventory \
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

Train on the persistent regret task set in exact JSON order. Discarded or
unscored rows are skipped:

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --regret-task-set regret_score/gemini-2.5-pro/regret_scores.json \
  --model "${TINKER_MODEL:-Qwen/Qwen3-4B-Instruct-2507}" \
  --num-steps 50 \
  --group-size 2 \
  --groups-per-batch 1 \
  --learning-rate 4e-5 \
  --lora-rank 32 \
  --max-tokens 2048 \
  --max-steps 40 \
  --output-dir output/griddly_train_regret_set
```

## Snapshot Commands

Create/refresh golden snapshot:

```bash
./scripts/create_golden_snapshot.sh w8rl_golden
```

List/validate:

```bash
./scripts/snapshot_manager.sh list
./scripts/snapshot_manager.sh validate w8rl_golden
```
