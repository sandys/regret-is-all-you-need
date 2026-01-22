from pathlib import Path


def test_openenv_runner_health_requires_ray_serve():
    """OpenEnv runner should enforce Ray Serve backend in health check."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.py"
    source = path.read_text()

    assert '"backend"' in source or "'backend'" in source, (
        "Health check must validate backend field"
    )
    assert "ray_serve" in source, (
        "Health check must require backend == 'ray_serve'"
    )
