"""
Lint test to ensure Tinker EnvActor uses CDP_URL/ADB_HOST overrides.
"""

from pathlib import Path


def test_tinker_env_actor_reads_cdp_env():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "tinker" / "dataset.py"
    source = path.read_text()

    assert "CDP_URL" in source, "Tinker EnvActor config must honor CDP_URL env override"


def test_tinker_env_actor_reads_adb_env():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "tinker" / "dataset.py"
    source = path.read_text()

    assert "ADB_HOST" in source, "Tinker EnvActor config must honor ADB_HOST env override"
