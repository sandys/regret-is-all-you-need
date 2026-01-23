from pathlib import Path


def test_session_manager_validates_actor_state_on_reuse():
    source = Path("w8_rl/openenv/session_manager.py").read_text()
    assert "get_state.remote" in source, "SessionManager must validate actor state before reuse"
    assert "EnvState.DEGRADED" in source, "SessionManager must reject DEGRADED actors"
