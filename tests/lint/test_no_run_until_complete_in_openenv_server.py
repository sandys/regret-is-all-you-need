"""Lint rule: OpenEnv server must not call run_until_complete (async loop conflict)."""

from pathlib import Path


def test_no_run_until_complete_in_openenv_server():
    """Prevent nested event loop usage inside FastAPI handlers."""
    server_dir = Path("w8_rl/openenv/server")
    hits = []
    for path in server_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "run_until_complete" in text:
            hits.append(str(path))
    assert not hits, f"run_until_complete not allowed in OpenEnv server: {hits}"
