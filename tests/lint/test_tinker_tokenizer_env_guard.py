from pathlib import Path


def test_tokenizer_env_guard_for_hf_transfer() -> None:
    """
    Ensure load_tokenizer guards HF_HUB_ENABLE_HF_TRANSFER with hf_transfer import.
    """
    src = Path("w8_rl/tinker/compat.py").read_text(encoding="utf-8")
    assert "HF_HUB_ENABLE_HF_TRANSFER" in src
    assert "hf_transfer" in src
    assert "Install it or unset HF_HUB_ENABLE_HF_TRANSFER" in src

