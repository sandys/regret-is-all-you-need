# Griddly CookMePasta Architecture

## Overview

The generated-level pipeline creates new CookMePasta tasks from two sources:

1. OpenAI generates candidate boards.
2. A human provides a board string.

Both sources converge into the same downstream flow:

```text
candidate board
  -> local structural validation
  -> task folder materialization
  -> browser CDP validation
  -> browser CDP oracle solve
  -> Gemini eval through existing framework script
  -> browser CDP oracle replay
  -> browser CDP learnability metrics
  -> sorted JSON score file
```

There are two creation pipelines, but only one scoring pipeline.

## Main Components

| Component | Path | Role |
|-----------|------|------|
| Level CLI | `w8_rl/griddly/cookmepasta_cli.py` | Entry points for OpenAI generation, human generation, validation, and scoring |
| Level helpers | `w8_rl/griddly/cookmepasta_levels.py` | Task creation, YAML parsing, CDP orchestration, eval output parsing |
| Base task | `tasks/griddly_cookmepasta/` | Template copied for every generated task |
| Browser CDP client | `w8_rl/browser/cdp_client.py` | Calls ChromiumRL CDP methods |
| Browser reward helpers | `w8_rl/rewards/chromiumrl.py` | Extracts YAML-derived reward/object rules |
| Runtime eval script | `scripts/run_all_tasks.sh` | Existing Docker/Ray/Android/Gemini evaluation flow |
| Android browser | `android_world/docker_setup/apks/WootzApp-x86_64.apk` | WootzApp with ChromiumRL CDP domain |
| Chromium CDP implementation | `/data/kritagya/wootzapp-cdp/chromium/src/third_party/blink/renderer/core/inspector/inspector_chromiumrl_agent.cc` | Implements browser-side validation, oracle, rewards, and metrics |

## Data Flow

### Generation

OpenAI generation:

```text
OPENAI_API_KEY
  -> request_openai_levels()
  -> JSON levels array
  -> GeneratedLevel objects
```

Human generation:

```text
--board string
  -> normalize_board()
  -> GeneratedLevel object
```

Both go through:

```text
create_tasks_from_levels()
  -> validate_board_rows()
  -> write_task_files()
  -> tasks/cookmepasta_<source>_<timestamp>_<name>/
  -> generated_tasks/cookmepasta/latest_generation.json
```

### Scoring

For each task id:

```text
validate_task_with_browser()
  -> ChromiumRL.validateGridLevel

solve_level_oracle_with_browser()
  -> ChromiumRL.solveGridOracle

if invalid or no oracle:
  -> discard task

run_eval_command()
  -> scripts/run_all_tasks.sh --task <task_id> --model gemini-2.5-pro
  -> Gemini plays the level in WootzApp
  -> policy reward parsed from eval output

replay_oracle_actions_with_browser()
  -> real WootzApp game path
  -> captures grid state per action
  -> ChromiumRL.computeGridReward

compute_level_metrics_with_browser()
  -> ChromiumRL.computeLevelMetrics
  -> policyRatio and learnability
```

## Browser Is The Authority

The browser provides the authoritative behavior for generated tasks:

| Stage | Browser CDP command |
|-------|---------------------|
| Structural browser validation | `ChromiumRL.validateGridLevel` |
| Oracle planning | `ChromiumRL.solveGridOracle` |
| Oracle replay reward | `ChromiumRL.computeGridReward` |
| Policy ratio and learnability | `ChromiumRL.computeLevelMetrics` |

Python is orchestration glue. It reads/writes files, calls CDP, runs the eval
script, and sorts the final JSON.

## Runtime Stack

```text
Host
  /data/kritagya/griddly
    scripts/run_all_tasks.sh
    docker compose -f docker-compose.ray.yml --profile standalone
      griddly-ray-head
      griddly-ray-worker
      griddly-android-world
        Android emulator
        WootzApp APK
        ChromiumRL CDP domain
```

Typical local visible ports:

```text
noVNC: http://localhost:6081
CDP:   ws://localhost:49224
Ray:   http://localhost:8275
```

## Source Of Truth Files

The base CookMePasta task controls the rules:

```text
tasks/griddly_cookmepasta/griddly.yaml
tasks/griddly_cookmepasta/metadata.json
```

Generated tasks should copy the base task and only replace:

- `Environment.Levels`
- `metadata.instance_id`
- generation metadata fields
- `source.json`

Do not fork reward constants into a separate static config unless the browser
also reads the same source.
