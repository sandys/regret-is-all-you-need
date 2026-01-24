"""
Lint test to ensure Tinker runner disables ground-truth by default.
"""

from pathlib import Path


def test_tinker_runner_sets_ground_truth_env():
    script = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_tinker.sh"
    source = script.read_text()

    assert "W8RL_D2C_GROUND_TRUTH" in source, (
        "run_design2code_tinker.sh must pass W8RL_D2C_GROUND_TRUTH into ray-worker"
    )
