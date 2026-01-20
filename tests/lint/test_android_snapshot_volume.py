from pathlib import Path


def test_android_avd_snapshot_volume_configured():
    content = Path("docker-compose.ray.yml").read_text()

    assert "android-dot-android:" in content, "android-dot-android volume must be declared"
    assert "android-emulator:" in content, "android-emulator volume must be declared"
    assert "/root/.android" in content, "android-dot-android volume must mount to /root/.android"
    assert "/root/android_emulator" in content, "android-emulator volume must mount to /root/android_emulator"
    assert "EMULATOR_SNAPSHOT_ENABLE" in content, "snapshot enable env var should be wired in compose"
