---
name: griddly-cookmepasta
description: >
  Operator reference for generated CookMePasta tasks in the Griddly pipeline.
  Use when generating OpenAI or human levels, validating through browser CDP,
  scoring with Gemini, debugging oracle failures, or rebuilding the browser and
  Docker runtime.
---

# Griddly CookMePasta Skill

This skill covers the current CookMePasta curriculum pipeline:

```text
OpenAI board generation
Human board input
  -> generated task folders
  -> browser CDP validation
  -> browser CDP oracle planning
  -> Gemini policy eval through scripts/run_all_tasks.sh
  -> browser CDP oracle replay
  -> browser CDP policy ratio and learnability
  -> sorted JSON score file
```

## Operating Rules

1. CookMePasta generated levels live under `tasks/cookmepasta_*`.
2. The base template is `tasks/griddly_cookmepasta`.
3. Do not hardcode object characters in new logic. Extract them from
   `griddly.yaml` through `extract_grid_reward_rules_from_yaml`.
4. Browser CDP is the source of truth for generated-level validation, oracle
   planning, reward replay, policy ratio, and learnability.
5. Python may orchestrate calls, create files, and parse eval logs. It should not
   replace browser-side oracle or reward semantics.
6. Structural validation only catches malformed boards. A structurally valid
   board can still be unsolvable and must be discarded if browser oracle fails.
7. Gemini scoring must run through `scripts/run_all_tasks.sh` so it uses the same
   Android/WootzApp path as normal framework evaluation.
8. After Chromium CDP changes, build `chrome_public_apk`, copy the APK into
   `android_world/docker_setup/apks/`, rebuild Docker, and restart the stack.
9. When running visible eval, state the noVNC port before the run. Recent local
   runs used `http://localhost:6081` and CDP `ws://localhost:49224`.

## Important Commands

Generate OpenAI tasks:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli openai \
  --count 3 \
  --model "${OPENAI_MODEL:-gpt-4.1-mini}"
```

Generate one human task:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli human \
  --name easy_push_line \
  --description "Short solvable CookMePasta board" \
  --board 'wwwwwwwwwwwwww\nwA.pb.ot.....w\nw............w\nw............w\nw............w\nw............w\nwwwwwwwwwwwwww'
```

Validate one task through browser CDP:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli validate \
  --task-dir tasks/<task_id> \
  --cdp-url ws://localhost:49224
```

Score tasks:

```bash
python3 -m w8_rl.griddly.cookmepasta_cli score \
  --task-id <task_id_1> \
  --task-id <task_id_2> \
  --model gemini-2.5-pro \
  --cdp-url ws://localhost:49224 \
  --output-json generated_tasks/cookmepasta/latest_scores.json
```

Rebuild browser and Docker after CDP changes:

```bash
cd /data/kritagya/wootzapp-cdp/chromium/src
autoninja -C out/Release_x64 chrome_public_apk

cd /data/kritagya/griddly
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp.apk
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp-x86_64.apk
docker compose -f docker-compose.ray.yml --profile standalone build
```

## Reference Files

- `architecture.md`: end-to-end components and data movement.
- `level-generation.md`: board generation constraints and prompt guidance.
- `task-format.md`: generated task directory and metadata contract.
- `browser-oracle-and-rewards.md`: CDP methods, oracle algorithm, reward flow.
- `workflows.md`: practical command recipes.
- `troubleshooting.md`: common failures and fixes.
