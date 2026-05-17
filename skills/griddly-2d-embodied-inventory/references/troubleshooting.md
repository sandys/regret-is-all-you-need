# Troubleshooting

## Docker Daemon Not Running

Symptom:

```text
Docker daemon is not reachable
```

Fix:

```bash
sudo systemctl start docker
docker info
```

or:

```bash
sudo service docker start
docker info
```

## Missing APK, Secret, Or Env

Run:

```bash
./scripts/griddly_doctor.sh --require-openai
```

Required files:

```text
.env
secrets/gcp-service-account.json
android_world/docker_setup/apks/WootzApp-x86_64.apk
```

## Ports Already In Use

Default ports:

```text
CDP 49224
noVNC 6081
Ray dashboard 8275
Ray GCS 6379
Ray client 10001
```

Use alternate ports by editing the relevant `HOST_*` values in `.env`, then
restart:

```bash
./scripts/griddly_runtime.sh restart
./scripts/griddly_runtime.sh status
```

## CDP Does Not Respond

Check:

```bash
./scripts/griddly_runtime.sh status
docker logs griddly-android-world --tail 100
```

Restart:

```bash
./scripts/griddly_runtime.sh restart
```

Expected CDP identity:

```text
Android-Package: com.wootzapp.web
Browser: Chrome/127...
```

## noVNC Shows Wrong Page

Trust CDP first:

```bash
./scripts/griddly_runtime.sh status
```

Confirm task YAML was pushed:

```bash
docker exec griddly-android-world adb -s emulator-5554 shell \
  ls -l /storage/emulated/0/Android/data/com.wootzapp.web/files/griddly/
```

## Generated Task Is Discarded

`discarded: true` means validation or oracle failed.

Common causes:

- malformed board
- unknown character
- missing avatar or required objects
- objects are reachable but cannot be pushed into a complete meal
- lock exists but key/path setup is bad

Structural validation is not the same as solvability. If browser oracle fails,
discard or regenerate the task.

## Gemini Gets Stuck Around Objects

Check `tasks/2D_Embodied_Manipulation_With_Inventory/metadata.json`. It must explain that objects
combine only when one object is pushed directly into another along the same row
or column. Adjacent side-by-side objects do not combine by sliding next to them.

## Browser APK Is Old

Rebuild and copy:

```bash
cd /data/kritagya/wootzapp-cdp/chromium/src
autoninja -C out/Release_x64 chrome_public_apk

cd /data/kritagya/griddly
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp.apk
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk android_world/docker_setup/apks/WootzApp-x86_64.apk
docker compose -f docker-compose.ray.yml --profile standalone build
```

## Tests To Run

```bash
python3 -m pytest \
  tests/griddly/test_embodied_inventory_levels.py \
  tests/lint/test_griddly_embodied_inventory_artifacts.py \
  tests/lint/test_lint_coverage.py \
  -q
```

```bash
git diff --check
```
