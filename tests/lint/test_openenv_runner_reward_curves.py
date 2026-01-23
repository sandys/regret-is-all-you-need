from pathlib import Path


def test_openenv_runner_supports_episodes_and_steps_outputs():
    code = Path("scripts/run_design2code_openenv.py").read_text(encoding="utf-8")
    assert "--episodes" in code
    assert ".steps.jsonl" in code
    assert ".steps.csv" in code
