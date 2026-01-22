from pathlib import Path


def test_openenv_runner_uses_ray_head_base_url():
    """OpenEnv runner should target ray-head:8000 from ray-worker container."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.sh"
    source = path.read_text()

    assert "--base-url \"http://ray-head:8000\"" in source or "--base-url http://ray-head:8000" in source, (
        "run_design2code_openenv.sh must set --base-url http://ray-head:8000"
    )
