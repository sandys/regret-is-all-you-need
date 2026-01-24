"""
Lint tests for Tinker Ray timeout env wiring.
"""

from pathlib import Path


def test_tinker_ray_utils_reads_timeout_env():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "tinker" / "ray_utils.py"
    source = path.read_text()

    assert "W8RL_TINKER_RAY_TIMEOUT_S" in source, (
        "Tinker ray_utils must read W8RL_TINKER_RAY_TIMEOUT_S for default timeout"
    )


def test_tinker_runner_sets_timeout_env():
    script = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_tinker.sh"
    source = script.read_text()

    assert "W8RL_TINKER_RAY_TIMEOUT_S" in source, (
        "run_design2code_tinker.sh must pass W8RL_TINKER_RAY_TIMEOUT_S into ray-worker"
    )
