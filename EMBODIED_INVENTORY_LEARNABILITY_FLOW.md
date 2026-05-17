# 2D Embodied Manipulation With Inventory Learnability Flow

Use this flow to generate 10 OpenAI 2D Embodied Manipulation With Inventory levels, add human-created
levels, score all generated tasks, and write one persistent per-model regret JSON.

Final output:

```text
generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
regret_score/<model>/regret_scores.json
oracle_score/oracle_scores.json
```

## 1. Place Required Files

From a fresh clone, place these files in the repo:

```text
.env
secrets/gcp-service-account.json
android_world/docker_setup/apks/WootzApp-x86_64.apk
```

Start from `.env.example`:

```bash
cp .env.example .env
```

Edit `.env` with credentials and any port changes. Do not pass port variables
inline in CLI commands.

Required `.env` keys for this flow:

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

## 2. Check Setup

```bash
./scripts/griddly_doctor.sh --require-openai
```

Fix every `[ERROR]` before continuing.

## 3. Build Runtime

```bash
docker compose -f docker-compose.ray.yml --profile standalone build
```

## 4. Start Browser/CDP Runtime

```bash
./scripts/griddly_runtime.sh start
./scripts/griddly_runtime.sh status
```

If a port is busy, edit the relevant `HOST_*` value in `.env`, then run:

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

Inspect generated task ids:

```bash
cat generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_generation.json | python3 -m json.tool
```

## 6. Generate Human Levels

Run the human command once per human board.

Example:

```bash
python3 -m w8_rl.griddly.inventory_cli human \
  --name human_easy_1 \
  --description "Simple push-line level" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

Board rules:

- use 7 rows
- use 14 characters per row
- surround the board with walls `w`
- include exactly one avatar `A`
- include at least one `p`, `b`, `o`, and `t`
- use only characters defined in `tasks/2D_Embodied_Manipulation_With_Inventory/griddly.yaml`

## 7. Select Generated Tasks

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

If old generated tasks already exist, manually edit `/tmp/2d_embodied_inventory_tasks.txt`
to include only the task ids from this run.

## 8. Score All Tasks

```bash
KEEP_STACK=1 python3 -m w8_rl.griddly.inventory_cli score --task-list-file /tmp/2d_embodied_inventory_tasks.txt --model gemini-2.5-pro --output-json generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json
```

The score command reads CDP host port from `.env`. It also updates the
persistent per-model regret file and the shared oracle score file:

```text
regret_score/gemini-2.5-pro/regret_scores.json
oracle_score/oracle_scores.json
```

`regret_scores.json` is cumulative for the selected policy model and is sorted
for training: highest `learnability` first, then lowest `regret_score`, with
unscored rows last.

## 9. Read Final JSON

```bash
cat generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json | python3 -m json.tool
cat regret_score/gemini-2.5-pro/regret_scores.json | python3 -m json.tool
cat oracle_score/oracle_scores.json | python3 -m json.tool
```

Compact table:

```bash
python3 - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("generated_tasks/2D_Embodied_Manipulation_With_Inventory/latest_scores.json").read_text())
for item in data["results"]:
    print(
        item["task_id"],
        "discarded=", item.get("discarded"),
        "oracle=", item.get("oracle_reward"),
        "policy=", item.get("policy_reward"),
        "regret=", item.get("regret_score"),
        "ratio=", item.get("policy_ratio"),
        "learnability=", item.get("learnability"),
    )
PY
```

## 10. Stop Runtime

```bash
./scripts/griddly_runtime.sh stop
```

## 11. Train On The Regret Task Set

After scoring, train on the same trainable tasks in the exact JSON order.
Rows marked `discarded` or missing `learnability` are skipped:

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
