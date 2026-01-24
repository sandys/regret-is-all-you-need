"""
Lint test: Architecture docs must show task container separate from android-world.

This test ensures the documentation correctly represents the container architecture.
"""

from pathlib import Path


def test_task_container_separate_in_docs():
    """Architecture docs must show task container separate from android-world."""
    tinker_md = Path("TINKER.md")
    if not tinker_md.exists():
        # Skip if TINKER.md doesn't exist
        return

    source = tinker_md.read_text()

    # Must show task container spawned separately
    has_task_container = "task-{instance_id}" in source or "spawned by EnvActor" in source
    assert has_task_container, (
        "TINKER.md must document that task containers are spawned by EnvActor, "
        "separate from android-world container"
    )

    # Must show ray-worker container
    assert "ray-worker" in source.lower(), (
        "TINKER.md must document ray-worker container"
    )

    # Must show android-world container
    assert "android-world" in source.lower(), (
        "TINKER.md must document android-world container"
    )
