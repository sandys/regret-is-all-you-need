from pathlib import Path


def test_ray_worker_creates_rollout_tmp_dir():
    dockerfile = Path("Dockerfile.ray-worker").read_text()

    assert "/tmp/rollout/screenshots" in dockerfile, (
        "Dockerfile.ray-worker must create /tmp/rollout/screenshots for EnvActor"
    )
