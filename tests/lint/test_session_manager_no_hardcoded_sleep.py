from pathlib import Path


def test_session_manager_no_fixed_sleep():
    source = Path("w8_rl/openenv/session_manager.py").read_text()
    assert "sleep(2.0)" not in source
    assert "sleep(2)" not in source
