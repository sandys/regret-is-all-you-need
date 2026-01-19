from pathlib import Path


ADB_GUARD_PATH = "android_world/docker_setup/adb_guard.sh"

ADB_GUARD_REQUIRED = [
    "android_world/docker_setup/s6/android_world/run",
    "android_world/docker_setup/s6/cdp-bridge/run",
    "android_world/docker_setup/s6/install-apks/run",
    "android_world/docker_setup/start_emu_headless.sh",
]


def test_adb_guard_script_exists():
    assert Path(ADB_GUARD_PATH).exists(), "adb_guard.sh must exist in android_world/docker_setup"


def test_adb_guard_used_in_android_scripts():
    missing = []
    for path in ADB_GUARD_REQUIRED:
        content = Path(path).read_text()
        if "adb_guard.sh" not in content or "ensure_adb_ready" not in content:
            missing.append(path)

    assert not missing, f"adb_guard.sh/ensure_adb_ready missing in: {missing}"


def test_adb_device_ready_marker_used():
    expected_marker = "adb-device-ready"
    required = [
        "android_world/docker_setup/s6/android_world/run",
        "android_world/docker_setup/s6/cdp-bridge/run",
        "android_world/docker_setup/s6/install-apks/run",
        "android_world/docker_setup/start_emu_headless.sh",
    ]

    missing = []
    for path in required:
        content = Path(path).read_text()
        if expected_marker not in content:
            missing.append(path)

    assert not missing, f"adb-device-ready marker not referenced in: {missing}"


def test_start_emu_headless_handles_empty_adb_and_boot_failures():
    content = Path("android_world/docker_setup/start_emu_headless.sh").read_text()

    assert "grep emulator" not in content, "Avoid grep pipelines that fail under set -e"
    assert "awk '/emulator" in content, "Expected safe emulator kill loop using awk"
    assert "getprop sys.boot_completed" in content, "Boot completion check is required"

    boot_lines = [line for line in content.splitlines() if "getprop sys.boot_completed" in line]
    assert boot_lines, "Boot completion line missing"
    assert any("|| true" in line for line in boot_lines), "Boot check must tolerate adb failures"
