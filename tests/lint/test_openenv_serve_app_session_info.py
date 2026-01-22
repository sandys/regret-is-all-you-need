from pathlib import Path


def test_serve_app_uses_session_info():
    """serve_app should use get_session_info to avoid non-serializable fields."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"
    source = path.read_text()

    assert "get_session_info" in source, (
        "serve_app must call get_session_info instead of get_session"
    )
