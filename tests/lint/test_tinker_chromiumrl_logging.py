"""
Lint tests to ensure Tinker results include ChromiumRL signals.
"""

from pathlib import Path


def test_tinker_env_adapter_logs_chromiumrl_signals():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "tinker" / "env_adapter.py"
    source = path.read_text()

    assert "chromiumrl_signals" in source, (
        "TinkerEnvAdapter must include chromiumrl_signals in StepResult.logs"
    )


def test_tinker_runner_writes_logs():
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_tinker.py"
    source = path.read_text()

    assert "\"logs\": step_result.logs" in source, (
        "run_design2code_tinker.py must persist StepResult.logs in results output"
    )
