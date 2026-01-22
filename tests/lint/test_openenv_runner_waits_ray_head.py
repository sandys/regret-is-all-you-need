from pathlib import Path


def test_openenv_runner_waits_for_ray_head():
    """OpenEnv runner should wait for ray-head before running worker."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.sh"
    source = path.read_text()

    assert "wait_for_ray_head" in source, (
        "run_design2code_openenv.sh must wait for ray-head readiness"
    )
