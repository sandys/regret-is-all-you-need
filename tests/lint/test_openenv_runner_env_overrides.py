from pathlib import Path


def test_openenv_runner_sets_cdp_and_adb_env():
    """OpenEnv runner should set CDP/ADB overrides for android-world."""
    path = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_openenv.py"
    source = path.read_text()

    assert "W8RL_CDP_URL" in source, "run_design2code_openenv.py must set W8RL_CDP_URL"
    assert "W8RL_ADB_HOST" in source, "run_design2code_openenv.py must set W8RL_ADB_HOST"
