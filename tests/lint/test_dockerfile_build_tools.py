from pathlib import Path


def test_ray_worker_has_build_essential():
    dockerfile = Path("Dockerfile.ray-worker").read_text()
    assert "build-essential" in dockerfile, "Dockerfile.ray-worker must install build-essential for native deps"

