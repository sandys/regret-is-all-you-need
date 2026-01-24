"""
Lint test to ensure Tinker runner passes CDP/ADB env overrides into ray-worker.
"""

from pathlib import Path


def test_tinker_runner_sets_cdp_env():
    script = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_tinker.sh"
    source = script.read_text()

    assert "-e CDP_URL=" in source, "run_design2code_tinker.sh must pass CDP_URL into ray-worker"


def test_tinker_runner_sets_adb_env():
    script = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_tinker.sh"
    source = script.read_text()

    assert "-e ADB_HOST=" in source, "run_design2code_tinker.sh must pass ADB_HOST into ray-worker"
