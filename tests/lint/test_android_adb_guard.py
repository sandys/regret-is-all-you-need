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


def test_grep_guarded_under_pipefail():
    """grep in pipelines under pipefail must be guarded with || true.

    grep returns exit code 1 when no matches found, which kills the script
    under set -eo pipefail. Guard with (grep ... || true) or similar.
    """
    import re

    # Scripts that use pipefail
    pipefail_scripts = [
        "android_world/docker_setup/s6/cdp-bridge/run",
    ]

    # Regex to find grep in pipelines: | grep, |grep, | (grep
    grep_in_pipeline_re = re.compile(r'\|\s*\(?grep')

    violations = []
    for path in pipefail_scripts:
        content = Path(path).read_text()

        # Check if pipefail is enabled
        if "pipefail" not in content:
            continue

        lines = content.splitlines()
        for lineno, line in enumerate(lines, 1):
            # Skip comments
            if line.strip().startswith("#"):
                continue

            # Look for grep in pipelines without guards
            # Patterns that are OK:
            # - (grep ... || true) - subshell guard with || true inside
            # - grep ... || true - at end
            # - grep ... || <anything> - any fallback is a guard
            # - grep -q in conditionals
            # - grep not at end of pipeline (| grep ... | cmd) - cmd handles empty
            match = grep_in_pipeline_re.search(line)
            if not match:
                continue

            grep_pos = match.start()

            # Check if guarded with subshell containing || true
            if "(grep" in line and "|| true)" in line:
                continue

            # Check if || appears after grep (any fallback is a guard)
            fallback_pos = line.find("||", grep_pos)
            if fallback_pos != -1:
                continue

            # Check if grep is followed by another pipe (not at end of pipeline)
            # e.g., "| grep foo | cut" - cut handles empty input
            after_match = line[match.end():]
            if "|" in after_match:
                continue

            # grep -q in conditionals is OK
            if "grep -q" in line:
                if line.strip().startswith("if ") or "&&" in line:
                    continue

            violations.append(f"{path}:{lineno}: {line.strip()}")

    assert not violations, (
        "Unguarded grep in pipeline under pipefail (use (grep ... || true)):\n"
        + "\n".join(violations)
    )


def test_marker_timeout_uses_emulator_timeout():
    """Marker wait timeouts must align with EMULATOR_TIMEOUT.

    All s6 services that wait for the device ready marker should use
    ${MARKER_TIMEOUT:-${EMULATOR_TIMEOUT:-300}} instead of hardcoded values.
    This ensures cold boots on slow hosts don't timeout prematurely.
    """
    s6_scripts = [
        "android_world/docker_setup/s6/android_world/run",
        "android_world/docker_setup/s6/cdp-bridge/run",
        "android_world/docker_setup/s6/install-apks/run",
    ]

    violations = []
    for path in s6_scripts:
        content = Path(path).read_text()

        # Check if script waits for marker
        if "adb-device-ready" not in content:
            continue

        # Look for hardcoded timeout values (timeout=300, MARKER_TIMEOUT=300, etc.)
        lines = content.splitlines()
        for lineno, line in enumerate(lines, 1):
            if line.strip().startswith("#"):
                continue

            # Check for hardcoded timeout assignments
            if "timeout=" in line.lower() or "marker_timeout=" in line.lower():
                # OK if it references EMULATOR_TIMEOUT
                if "EMULATOR_TIMEOUT" in line:
                    continue
                # OK if it's just using the variable
                if line.strip().startswith("if ") or "lt $" in line:
                    continue
                # Hardcoded value
                if any(c.isdigit() for c in line.split("=")[-1] if c not in "${}:-"):
                    # Check it's not the proper pattern
                    if "${MARKER_TIMEOUT:-${EMULATOR_TIMEOUT" not in line:
                        violations.append(f"{path}:{lineno}: {line.strip()}")

    assert not violations, (
        "Marker timeouts must use ${MARKER_TIMEOUT:-${EMULATOR_TIMEOUT:-300}}:\n"
        + "\n".join(violations)
    )


def test_env_reset_ensures_adb_connect():
    """env_reset must ensure adb connect is called before adb commands."""
    content = Path("w8_rl/rollout/env_reset.py").read_text()

    assert "def adb_connect" in content, "env_reset.py must define adb_connect helper"
    assert "adb_connect(" in content, "env_reset.py must call adb_connect before adb commands"
    assert " connect " in content, "adb_connect should invoke an adb connect command"
    assert "container:" in content, "env_reset should support container: adb hosts via docker exec"
