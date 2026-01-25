"""
Lint: Docker build context must exclude large runtime artifacts.

Missing .dockerignore causes extremely slow builds and can make training
appear "stuck" while Docker sends huge contexts and runs chown over them.
"""

from pathlib import Path


def test_dockerignore_exists_and_excludes_runtime_dirs() -> None:
    dockerignore = Path(".dockerignore")
    assert dockerignore.exists(), ".dockerignore must exist at repo root"

    content = dockerignore.read_text()
    for required in ("output/", "checkpoints/", "data/"):
        assert required in content, (
            f".dockerignore must exclude runtime artifact directory: {required}"
        )

