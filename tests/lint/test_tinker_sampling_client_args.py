from pathlib import Path


def test_sampling_client_uses_base_model_arg():
    compat = Path("w8_rl/tinker/compat.py").read_text()
    assert "create_sampling_client(base_model=" in compat, "Tinker sampling client must use base_model param"
