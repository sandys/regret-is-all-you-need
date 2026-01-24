from pathlib import Path


def test_tinker_runner_uses_sample_async():
    runner = Path("scripts/run_design2code_tinker.py").read_text()
    assert "sample_async" in runner, "Tinker runner should use sample_async to avoid sync-in-async warnings"

