from pathlib import Path


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _docker_compose_network_name() -> str:
    compose = _read("docker-compose.ray.yml")
    for line in compose.splitlines():
        if line.strip().startswith("name:"):
            name = line.split(":", 1)[1].strip()
            if name:
                return name
    raise AssertionError("docker-compose.ray.yml missing networks.name")


def test_defaults_match_compose_network():
    """
    Runtime bug guard: all default docker network names must match compose.

    If defaults are wrong, task containers attach to a different network and
    cannot resolve android-world or other services.
    """
    expected = _docker_compose_network_name()

    config = _read("w8_rl/config.py")
    assert f'network: str = "{expected}"' in config, (
        "w8_rl/config.py default network must match docker-compose.ray.yml"
    )

    executor = _read("w8_rl/tasks/executor.py")
    assert f'network: str = "{expected}"' in executor, (
        "w8_rl/tasks/executor.py default network must match docker-compose.ray.yml"
    )

    docker_builder = _read("w8_rl/tasks/docker_builder.py")
    assert f'network: str = "{expected}"' in docker_builder, (
        "w8_rl/tasks/docker_builder.py default network must match docker-compose.ray.yml"
    )

    default_yaml = _read("configs/default.yaml")
    assert f"network: {expected}" in default_yaml, (
        "configs/default.yaml default network must match docker-compose.ray.yml"
    )
