# CookMePasta Learnability Flow

Use this flow when you want to:

1. generate 10 AI-created CookMePasta levels
2. add 5 human-created CookMePasta levels
3. score all 15 levels
4. produce one final JSON sorted by learnability

Final output:

```text
generated_tasks/cookmepasta/latest_scores.json
```

## 1. Required Files

From a fresh clone, place these files in the repo:

```text
.env
secrets/gcp-service-account.json
android_world/docker_setup/apks/WootzApp-x86_64.apk
```

Minimum `.env`:

```bash
GOOGLE_APPLICATION_CREDENTIALS=/data/kritagya/griddly/secrets/gcp-service-account.json
GCP_PROJECT_ID=<gcp-project>
VERTEXAI_PROJECT=<gcp-project>
VERTEXAI_LOCATION=<gcp-region>
OPENAI_API_KEY=<openai-key>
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

Default ports:

```bash
./scripts/griddly_runtime.sh start
./scripts/griddly_runtime.sh status
```

If default ports are busy, use alternate ports:

```bash
HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
./scripts/griddly_runtime.sh start
```

Then verify:

```bash
HOST_CDP_PORT=49224 ./scripts/griddly_runtime.sh status
```

Use `ws://localhost:9224` for default ports, or `ws://localhost:49224` for the
alternate port example above.

## 5. Generate 10 AI Levels

```bash
python3 -m w8_rl.griddly.cookmepasta_cli openai --count 10
```

Inspect generated task ids:

```bash
cat generated_tasks/cookmepasta/latest_generation.json | python3 -m json.tool
```

## 6. Generate 5 Human Levels

Run the human command 5 times with different names and boards.

Example:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli human \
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
- allowed characters come from `tasks/griddly_cookmepasta/griddly.yaml`

Useful characters:

```text
A = avatar
. = floor
w = wall
p = raw pasta
b = boiling water
o = tomato
t = tuna
k = key
l = lock
```

## 7. Select The 15 Generated Tasks

List all generated CookMePasta tasks:

```bash
find tasks -maxdepth 1 -type d -name 'cookmepasta_*' -printf '%f\n' | sort
```

If the repo already contains old generated tasks, create a clean task list from
the newest generation manifest plus the human task names you just created.

Simple automatic list for a clean repo:

```bash
find tasks -maxdepth 1 -type d -name 'cookmepasta_*' -printf '%f\n' | sort > /tmp/cookmepasta_tasks.txt
cat /tmp/cookmepasta_tasks.txt
```

Expected count:

```bash
wc -l /tmp/cookmepasta_tasks.txt
```

## 8. Score All Tasks And Produce Learnability JSON

Default CDP port:

```bash
TASK_ARGS=$(awk '{printf " --task-id %s", $1}' /tmp/cookmepasta_tasks.txt)

KEEP_STACK=1 \
python3 -m w8_rl.griddly.cookmepasta_cli score \
  $TASK_ARGS \
  --model gemini-2.5-pro \
  --cdp-url ws://localhost:9224 \
  --output-json generated_tasks/cookmepasta/latest_scores.json
```

Alternate CDP port:

```bash
TASK_ARGS=$(awk '{printf " --task-id %s", $1}' /tmp/cookmepasta_tasks.txt)

HOST_CDP_PORT=49224 \
HOST_APPIUM_PORT=14724 \
HOST_ANDROID_CONSOLE_PORT=15556 \
HOST_ANDROID_ADB_PORT=15557 \
HOST_VNC_PORT=6081 \
HOST_RAY_GCS_PORT=6389 \
HOST_RAY_CLIENT_PORT=10011 \
HOST_RAY_DASHBOARD_PORT=8275 \
KEEP_STACK=1 \
python3 -m w8_rl.griddly.cookmepasta_cli score \
  $TASK_ARGS \
  --model gemini-2.5-pro \
  --cdp-url ws://localhost:49224 \
  --output-json generated_tasks/cookmepasta/latest_scores.json
```

## 9. Read Final JSON

```bash
cat generated_tasks/cookmepasta/latest_scores.json | python3 -m json.tool
```

Compact table:

```bash
python3 - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("generated_tasks/cookmepasta/latest_scores.json").read_text())
for item in data["results"]:
    print(
        item["task_id"],
        "discarded=", item.get("discarded"),
        "oracle=", item.get("oracle_reward"),
        "policy=", item.get("policy_reward"),
        "ratio=", item.get("policy_ratio"),
        "learnability=", item.get("learnability"),
    )
PY
```

## What The Score JSON Means

| Field | Meaning |
|-------|---------|
| `task_id` | Generated task folder name under `tasks/` |
| `discarded` | `true` if validation or browser oracle failed |
| `oracle_reward` | Reward from browser CDP oracle replay |
| `policy_reward` | Reward from Gemini policy eval |
| `policy_ratio` | `policy_reward / oracle_reward`, clipped to `[0, 1]` |
| `learnability` | `4 * policy_ratio * (1 - policy_ratio)` |

High learnability means the level is useful for training because the policy is
neither completely failing nor already perfect.

## Stop Runtime

```bash
./scripts/griddly_runtime.sh stop
```
