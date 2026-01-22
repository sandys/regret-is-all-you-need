from pathlib import Path


def test_design2code_skyrl_sets_cdp_isolation():
    content = Path("scripts/run_design2code_skyrl.py").read_text()

    assert "cdp_isolation" in content, "Design2Code SkyRL runner must set cdp_isolation"
    assert "per_worker_tabs" in content, "SkyRL runner should default cdp_isolation to per_worker_tabs"
