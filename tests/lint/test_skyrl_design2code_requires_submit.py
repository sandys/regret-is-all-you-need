from pathlib import Path


def test_skyrl_design2code_requires_submit():
    code = Path("w8_rl/skyrl/env/ray_backed_env.py").read_text(encoding="utf-8")
    assert "Design2Code episode ended without submit" in code
