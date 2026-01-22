from pathlib import Path


def test_openenv_runner_uses_ray_serve():
    """OpenEnv runner must use Ray Serve deployment, not uvicorn app."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.py"
    source = path.read_text()

    assert "serve.run" in source or "ray.serve" in source, (
        "run_design2code_openenv.py must use Ray Serve for OpenEnv deployment"
    )
    assert "serve_app" in source, (
        "run_design2code_openenv.py must reference w8_rl.openenv.serve_app deployment"
    )
    assert "uvicorn" not in source, (
        "run_design2code_openenv.py must not start the legacy uvicorn app"
    )
    assert "OpenEnvDeployment.bind" in source, (
        "run_design2code_openenv.py must bind OpenEnvDeployment with overrides"
    )
