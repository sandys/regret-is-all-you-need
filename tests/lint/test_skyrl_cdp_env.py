"""
Lint test to ensure SkyRL RayBackedTextEnv honors CDP_URL env var.
"""

from pathlib import Path


def test_ray_backed_env_reads_cdp_env():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "env" / "ray_backed_env.py"
    source = path.read_text()

    assert "CDP_URL" in source or "W8RL_CDP_URL" in source, (
        "RayBackedTextEnv must read CDP_URL/W8RL_CDP_URL from environment"
    )


def test_ray_backed_env_reads_adb_env():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "env" / "ray_backed_env.py"
    source = path.read_text()

    assert (
        "ADB_HOST" in source or "W8RL_ADB_HOST" in source or "ANDROID_CONTAINER" in source
    ), "RayBackedTextEnv must set adb_host from ADB_HOST/W8RL_ADB_HOST or ANDROID_CONTAINER"
