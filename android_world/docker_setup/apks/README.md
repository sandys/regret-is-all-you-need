# APKs Directory

Place APK files in this directory to have them automatically installed when the
`griddly-android-world` emulator boots.

## Usage

1. Copy `WootzApp.apk` and `WootzApp-x86_64.apk` into this directory.
2. Rebuild the Android image.
3. Recreate `griddly-android-world`.

The `install-apks` s6 service will:
- Wait for the emulator to fully boot
- Install each APK using `adb install -r` (replace existing)
- Log installation results

## Example

```bash
# Copy the Chromium/WootzApp build output.
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp.apk
cp /data/kritagya/wootzapp-cdp/chromium/src/out/Release_x64/apks/WootzApp.apk \
  android_world/docker_setup/apks/WootzApp-x86_64.apk

# Rebuild and restart
docker compose -f docker-compose.ray.yml --profile standalone build griddly-android-world
docker compose -f docker-compose.ray.yml --profile standalone up -d --force-recreate griddly-android-world

# Check installation logs
docker logs griddly-android-world 2>&1 | grep install-apks
```

## Notes

- APKs are installed with `-r` flag (replace if exists)
- Installation happens after emulator boot but before CDP bridge starts
- Failed installations are logged but don't stop the container
- Large APKs may take time to install; check logs for status
