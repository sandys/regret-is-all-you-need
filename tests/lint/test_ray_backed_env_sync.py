"""
Lint test to ensure RayBackedTextEnv sync bridge handles ObjectRefs safely.
"""

from pathlib import Path


def test_run_sync_uses_ray_wait_or_get():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "env" / "ray_backed_env.py"
    source = path.read_text()

    # Ensure _run_sync contains ray.wait or ray.get for ObjectRefs
    assert "def _run_sync" in source, "_run_sync must exist in ray_backed_env.py"
    assert "ray.wait" in source or "ray.get" in source, (
        "_run_sync must use ray.wait/ray.get for ObjectRef handling"
    )
