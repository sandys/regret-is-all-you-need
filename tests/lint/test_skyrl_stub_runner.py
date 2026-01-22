"""
Lint tests for SkyRL stub runner conformance.

Ensures reward curves are emitted and OpenHands policy is the default.
"""

from pathlib import Path


def get_stub_runner_path() -> Path:
    return Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "stub_runner.py"


def test_stub_runner_exists():
    path = get_stub_runner_path()
    assert path.exists(), f"Stub runner missing at {path}"


def test_stub_runner_has_policy_arg_default_openhands():
    source = get_stub_runner_path().read_text()
    # Check argparse default policy is openhands
    assert 'default="openhands"' in source, (
        "Stub runner must default --policy to openhands"
    )


def test_stub_runner_writes_reward_curves():
    source = get_stub_runner_path().read_text()
    assert ".steps.jsonl" in source, (
        "Stub runner must emit step-level JSONL reward curves (.steps.jsonl)"
    )
    assert ".steps.csv" in source, (
        "Stub runner must emit step-level CSV reward curves (.steps.csv)"
    )


def test_openhands_design2code_submit_path():
    source = get_stub_runner_path().read_text()
    assert "solve_design2code" in source, (
        "OpenHandsPolicy must use OpenHandsAgent.solve_design2code for Design2Code tasks"
    )
    assert "\"submit\"" in source or "submit" in source, (
        "OpenHandsPolicy must wrap HTML in submit action"
    )
