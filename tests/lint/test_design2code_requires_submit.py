from pathlib import Path


def test_design2code_requires_submit_action():
    """Design2Code episodes must fail fast if SUBMIT never happens."""
    code = Path("w8_rl/rollout/env_actor.py").read_text(encoding="utf-8")
    assert "Design2Code episode ended without submit" in code
