# Griddly CookMePasta Troubleshooting

## Path Confusion

The referenced zip folder on this machine is:

```text
/data/kritagya/lastest_zip
```

Not:

```text
/data/kritagya/latest_zip
```

The current working project is:

```text
/data/kritagya/griddly
```

Chromium source is:

```text
/data/kritagya/wootzapp-cdp/chromium/src
```

## Browser Or CDP Not Ready

Check containers:

```bash
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' | rg 'griddly|NAMES'
```

Check CDP:

```bash
curl -fsS http://localhost:49224/json/version | python3 -m json.tool
```

Expected:

```text
Android-Package: com.wootzapp.web
Browser: Chrome/127...
```

If it still shows a stale app/page, restart:

```bash
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans
```

Then start with the visible runtime command from `workflows.md`.

## noVNC Shows The Wrong Browser Or Old Page

Use the current visible port from the run. Recent local runs used:

```text
http://localhost:6081
```

The browser title can lag behind the loaded game. CDP readiness is more
authoritative than the noVNC title.

Verify CDP package and version:

```bash
curl -fsS http://localhost:49224/json/version | python3 -m json.tool
```

## OpenAI Generated Task Is Discarded

A generated board can pass structural validation but still fail oracle planning.

Example failure:

```json
{
  "valid": false,
  "info": {
    "reason": "oracle_planner_failed"
  }
}
```

Meaning:

- The board has valid dimensions and characters.
- The browser planner could not find a solution that creates `m`.
- The task is discarded before Gemini eval.

Common causes:

- `p/b` can create `c`, but `c` is trapped.
- `o/t` can create `s`, but `s` is trapped.
- `c` and `s` cannot be brought into a final straight push line.
- Walls split the map into disconnected chambers.
- A lock blocks an essential path and the key route is unusable.
- Ingredients are against walls with no standing square behind them.

Fix generation prompt:

- Ask for more floor around every ingredient.
- Keep the first few generated levels mostly open.
- Avoid multiple chambers unless the route is obviously solvable.
- Require at least one clear final push line for `c + s -> m`.

## `no_positive_oracle_transitions`

The browser could not extract positive product transitions from YAML-derived
rules.

Check:

```bash
python3 - <<'PY'
from pathlib import Path
from w8_rl.rewards.chromiumrl import extract_grid_reward_rules_from_yaml
rules = extract_grid_reward_rules_from_yaml(Path("tasks/griddly_cookmepasta/griddly.yaml"))
print(rules.keys())
print(rules.get("rewardRules", [])[:5])
print(rules.get("objectChars", {}))
PY
```

If reward rules or object chars are empty, the YAML parser path is broken.

## `oracle_replay_failed`

The planner found actions, but replay through browser grid simulation did not
reach `m`.

Likely causes:

- Planner transition extraction differs from reward replay extraction.
- Metadata `traversable_chars` or `blocking_chars` is wrong.
- The generated board includes a character not modeled by the planner.
- A Chromium change was built but the Docker image still has an older APK.

Fix:

1. Rebuild Chromium APK.
2. Copy APK to both framework APK names.
3. Rebuild Docker.
4. Restart Android container.
5. Re-run `validate` and `score`.

## Gemini Gets Stuck Sliding Along Ingredients

The model needs explicit game mechanics in `metadata.json`.

The metadata should explain:

- Ingredients do not combine just because they are adjacent.
- The chef must stand on the outside of one ingredient.
- The next move must push that ingredient directly into the other ingredient.
- Sliding parallel to adjacent objects does not combine them.
- If recent moves repeat, reposition to form a straight push line.

The current base metadata already includes these rules. Generated tasks inherit
from the base task.

## Gemini Policy Reward Is Missing

If `policy_reward` is `null`, the scoring CLI could not parse grid reward from
the eval output.

Check the score JSON tails:

```bash
cat generated_tasks/cookmepasta/latest_scores.json | python3 -m json.tool
```

Look at:

- `stdout_tail`
- `stderr_tail`
- `returncode`

Expected eval output contains lines like:

```text
[GriddlyEnv] Reward: 17.990 (Grid: 17.00, Explore: 1.00, Step: -0.01)
```

The parser sums the `Grid:` values.

## Port Already In Use

Use alternate host ports:

```bash
HOST_CDP_PORT=49224
HOST_VNC_PORT=6081
HOST_RAY_GCS_PORT=6389
HOST_RAY_CLIENT_PORT=10011
HOST_RAY_DASHBOARD_PORT=8275
```

Or stop stale containers:

```bash
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans
docker ps -a --filter "name=griddly" -q | xargs -r docker rm -f
```

## Build Appears To Use Old APK

Verify hashes:

```bash
sha256sum \
  /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp-x86_64.apk
```

Then rebuild full stack:

```bash
docker compose -f docker-compose.ray.yml --profile standalone build
```

The Android image must run the copied APK layer.

## Clean Reset

```bash
docker compose -f docker-compose.ray.yml --profile standalone down --remove-orphans
docker system prune -f
docker compose -f docker-compose.ray.yml --profile standalone build
```

Then start the visible runtime and rerun validation.
