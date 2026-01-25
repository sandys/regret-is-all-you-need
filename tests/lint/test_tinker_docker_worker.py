from pathlib import Path


def test_tinker_worker_dockerfile_inherits_base():
    dockerfile = Path("Dockerfile.ray-worker")
    assert dockerfile.exists(), "Dockerfile.ray-worker missing"
    content = dockerfile.read_text()
    assert "AS ray-worker-tinker" in content, "Tinker worker target missing in Dockerfile.ray-worker"


def test_tinker_service_defined_in_compose():
    compose = Path("docker-compose.ray.yml").read_text()
    assert "ray-worker-tinker:" in compose, "ray-worker-tinker service missing from docker-compose.ray.yml"
    assert "target: ray-worker-tinker" in compose, "ray-worker-tinker must use Dockerfile.ray-worker target"


def test_tinker_runner_uses_tinker_worker():
    script = Path("scripts/run_design2code_tinker.sh").read_text()
    assert "ray-worker-tinker" in script, "Tinker runner must use ray-worker-tinker service"
