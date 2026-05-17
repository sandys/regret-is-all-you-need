# Fresh Runbook

Use this when a user asks how to start from a fresh clone, generate AI/human
2D Embodied Manipulation With Inventory levels, and compute learnability.

## 1. Place Required Files

```bash
git clone <repo-url>
cd griddly
mkdir -p secrets android_world/docker_setup/apks
```

Required files:

```text
.env
secrets/gcp-service-account.json
android_world/docker_setup/apks/WootzApp-x86_64.apk
```

Start from `.env.example`, then edit credentials and ports in `.env`:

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

`OPENAI_API_KEY` and `OPENAI_MODEL` are required for AI level generation.
`TINKER_API_KEY` is only required for real Tinker training.

## 2. Start Docker Daemon

Linux with systemd:

```bash
sudo systemctl start docker
docker info
```

Linux without systemd:

```bash
sudo service docker start
docker info
```

Docker Desktop: start the app, then run `docker info`.

## 3. Preflight And Build

```bash
./scripts/griddly_doctor.sh --require-openai
docker compose -f docker-compose.ray.yml --profile standalone build
```

Fix every `[ERROR]` from the doctor before building/running.

## 4. Start Runtime

Default ports:

```bash
./scripts/griddly_runtime.sh start
./scripts/griddly_runtime.sh status
```

Default URLs:

```text
noVNC: http://localhost:6081
CDP: http://localhost:49224/json/version
Ray dashboard: http://localhost:8275
```

If default ports are busy, edit the relevant `HOST_*` value in `.env`, then
rerun:

```bash
./scripts/griddly_runtime.sh restart
./scripts/griddly_runtime.sh status
```

## 5. Generate 10 OpenAI Levels

```bash
python3 -m w8_rl.griddly.inventory_cli openai --count 10
```

The command logs the resolved provider and model before generation. Change
`OPENAI_MODEL` in `.env` or pass `--model <model>` to switch models.

## 6. Generate Human Levels

Example:

```bash
python3 -m w8_rl.griddly.inventory_cli human \
  --name human_easy_1 \
  --description "Simple human-created 2D Embodied Manipulation With Inventory level" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

Repeat with different `--name` and `--board` for more human levels.

## 7. Select Tasks

For a clean repo:

```bash
find tasks \
  -mindepth 2 \
  -maxdepth 2 \
  -type d \
  \( -path 'tasks/2D_Embodied_Manipulation_With_Inventory/human_*' -o -path 'tasks/2D_Embodied_Manipulation_With_Inventory/ai_*' \) \
  -printf '%P\n' \
  | sort > /tmp/2d_embodied_inventory_tasks.txt
cat /tmp/2d_embodied_inventory_tasks.txt
```

If the repo already contains old generated tasks, build the list manually from
the task ids printed by the generation commands.

## 8. Score Learnability

```bash
KEEP_STACK=1 \
python3 -m w8_rl.griddly.inventory_cli score \
  --task-list-file /tmp/2d_embodied_inventory_tasks.txt \
  --model gemini-2.5-pro \
  --output-json generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
```

## 9. Read Output

```bash
cat generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json | python3 -m json.tool
```

Final output:

```text
generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
regret_score/<model>/regret_scores.json
oracle_score/oracle_scores.json
```

The regret file is ordered for training: highest `learnability` first, then
lowest `regret_score`, with unscored rows last. Training skips discarded or
unscored rows.

## 10. Train On The Regret Task Set

```bash
./scripts/run_all_tasks.sh \
  --tinker \
  --regret-task-set regret_score/gemini-2.5-pro/regret_scores.json \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --num-steps 50 \
  --group-size 2 \
  --groups-per-batch 1 \
  --max-steps 40 \
  --output-dir output/griddly_train_regret_set
```

## 11. Stop Runtime

```bash
./scripts/griddly_runtime.sh stop
```
