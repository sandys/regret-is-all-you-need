# Griddly CookMePasta Workflows

## Environment Setup

Load credentials when needed:

```bash
cd /data/kritagya/griddly
set -a
. ./.env
set +a
```

Required credentials:

| Variable | Used for |
|----------|----------|
| `OPENAI_API_KEY` | OpenAI level generation |
| `GOOGLE_APPLICATION_CREDENTIALS` | Gemini via Vertex/GCP |
| `GCP_PROJECT_ID` or `VERTEXAI_PROJECT` | Gemini project |
| `VERTEXAI_LOCATION` | Gemini region |

## Build Browser APK

Run this after changing Chromium CDP code:

```bash
cd /data/kritagya/wootzapp-cdp/chromium/src
autoninja -C out/Release_x64 chrome_public_apk
```

Copy the APK into the framework:

```bash
cd /data/kritagya/griddly
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp.apk
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp-x86_64.apk
sha256sum \
  /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp-x86_64.apk
```

All hashes should match.

## Build Docker Stack

```bash
cd /data/kritagya/griddly
docker compose -f docker-compose.ray.yml --profile standalone build
```

Do not build only one service when APK or framework code changed. The full stack
keeps Android and Ray images in sync.

## Start Visible Runtime

Example local port mapping:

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
  griddly-android-world griddly-ray-head
```

Visible browser:

```text
http://localhost:6081
```

CDP:

```text
ws://localhost:49224
```

Readiness check:

```bash
curl -fsS http://localhost:49224/json/version | python3 -m json.tool
docker compose -f docker-compose.ray.yml --profile standalone ps
```

Expected browser:

```text
Chrome/127
Android-Package: com.wootzapp.web
```

## Generate OpenAI Tasks

```bash
python3 -m w8_rl.griddly.cookmepasta_cli openai \
  --count 3 \
  --model "${OPENAI_MODEL:-gpt-4.1-mini}"
```

Inspect:

```bash
cat generated_tasks/cookmepasta/latest_generation.json | python3 -m json.tool
find tasks -maxdepth 1 -type d -name 'cookmepasta_openai_*' | sort
```

## Generate Human Task

```bash
python3 -m w8_rl.griddly.cookmepasta_cli human \
  --name easy_push_line \
  --description "Short solvable board" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

## Validate Task Through Browser CDP

```bash
python3 -m w8_rl.griddly.cookmepasta_cli validate \
  --task-dir tasks/<task_id> \
  --cdp-url ws://localhost:49224
```

Valid output includes:

```json
{
  "valid": true,
  "issues": [],
  "width": 14,
  "height": 7,
  "avatarCount": 1,
  "unknownCellCount": 0
}
```

## Score Generated Tasks

The score command validates and asks the browser oracle for a plan before it
runs Gemini eval, so a CDP endpoint must already be up. If the runtime is not
running, start it first with the command in "Start Visible Runtime".

Before running, tell the operator the visible URL:

```text
Visible browser: http://localhost:6081
CDP: ws://localhost:49224
```

Run:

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
```

Keep a stable latest pointer:

```bash
cp "$OUT" generated_tasks/cookmepasta/latest_scores.json
```

## Inspect Results

```bash
cat generated_tasks/cookmepasta/latest_scores.json | python3 -m json.tool
```

Compact summary:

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
        "reason=", item.get("oracle_plan", {}).get("info", {}).get("reason"),
    )
PY
```

## Stop Runtime

```bash
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans
```

Use this before changing port mappings or if stale containers create conflicts.
