from pathlib import Path


def test_tinker_runner_uses_taskexecutor_for_single_task():
    code = Path("scripts/run_design2code_tinker.py").read_text(encoding="utf-8")
    assert "TaskExecutor" in code, "Runner must load TaskExecutor for single-task payload"
    assert "reference_image" in code, "Runner must validate reference_image for Design2Code"
