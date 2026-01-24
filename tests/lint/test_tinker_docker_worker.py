from pathlib import Path


def test_tinker_worker_dockerfile_inherits_base():
    dockerfile = Path("Dockerfile.ray-worker.tinker")
    assert dockerfile.exists(), "Dockerfile.ray-worker.tinker missing"
    content = dockerfile.read_text()
    assert "FROM rollout-ray-worker" in content, "Tinker worker must inherit from rollout-ray-worker"


def test_tinker_service_defined_in_compose():
    compose = Path("docker-compose.ray.yml").read_text()
    assert "ray-worker-tinker:" in compose, "ray-worker-tinker service missing from docker-compose.ray.yml"
    assert "Dockerfile.ray-worker.tinker" in compose, "ray-worker-tinker must use Dockerfile.ray-worker.tinker"


def test_tinker_runner_uses_tinker_worker():
    script = Path("scripts/run_design2code_tinker.sh").read_text()
    assert "ray-worker-tinker" in script, "Tinker runner must use ray-worker-tinker service"

