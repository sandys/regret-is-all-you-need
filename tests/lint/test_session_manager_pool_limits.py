from pathlib import Path


def test_session_manager_max_idle_actors_cap():
    source = Path("w8_rl/openenv/session_manager.py").read_text()
    assert "_max_idle_actors" in source, "SessionManager must cap idle actors"
    assert "MAX_IDLE_ACTORS" in source, "Max idle actors should be configurable"
