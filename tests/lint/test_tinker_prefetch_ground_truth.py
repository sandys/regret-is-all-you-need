"""
Lint test to ensure Tinker runner prefetches ground-truth dependencies.
"""

from pathlib import Path


def test_tinker_prefetch_env_flag():
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_tinker.py"
    source = path.read_text()

    assert "W8RL_D2C_PREFETCH" in source, (
        "run_design2code_tinker.py must honor W8RL_D2C_PREFETCH for ground-truth prefetch"
    )
    assert "W8RL_D2C_GROUND_TRUTH" in source, (
        "run_design2code_tinker.py must disable prefetch when ground truth is off"
    )


def test_tinker_prefetch_helper_called():
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_tinker.py"
    source = path.read_text()

    assert "_prefetch_ground_truth" in source, (
        "run_design2code_tinker.py must define and call _prefetch_ground_truth"
    )
