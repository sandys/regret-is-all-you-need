from pathlib import Path


def test_openenv_runner_execs_ray_head():
    """OpenEnv runner should start server in ray-head, client in ray-worker."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.sh"
    source = path.read_text()

    assert "ray-head" in source and "serve.run(OpenEnvDeployment" in source, (
        "run_design2code_openenv.sh must start Ray Serve on ray-head"
    )
    assert "serve.start(http_options={'host':'0.0.0.0'" in source or "serve.start(http_options={\"host\":\"0.0.0.0\"" in source, (
        "run_design2code_openenv.sh must start Serve with host 0.0.0.0"
    )
    assert "run --rm" in source and "ray-worker" in source, (
        "run_design2code_openenv.sh must run OpenEnv client in ray-worker"
    )
