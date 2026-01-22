from pathlib import Path


def test_serve_app_reads_cdp_env():
    """serve_app must honor W8RL_CDP_URL/CDP_URL env overrides."""
    path = Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "serve_app.py"
    source = path.read_text()

    assert "W8RL_CDP_URL" in source or "CDP_URL" in source, (
        "serve_app should read W8RL_CDP_URL/CDP_URL for RolloutConfig.cdp_url"
    )
    assert "W8RL_ADB_HOST" in source or "ADB_HOST" in source, (
        "serve_app should read W8RL_ADB_HOST/ADB_HOST for RolloutConfig.adb_host"
    )
