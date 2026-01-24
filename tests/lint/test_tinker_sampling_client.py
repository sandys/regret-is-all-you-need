from pathlib import Path


def test_tinker_client_uses_sampling_client_when_available():
    code = Path("w8_rl/tinker/compat.py").read_text(encoding="utf-8")
    assert "create_sampling_client" in code, "Should use create_sampling_client for Tinker sampling"
