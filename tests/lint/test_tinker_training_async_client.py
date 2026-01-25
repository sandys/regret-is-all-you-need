"""
Static lint for Tinker training client creation in async contexts.

Calling sync Tinker client creation inside asyncio.run(...) can deadlock and
stall long-running training jobs.
"""

from pathlib import Path


def test_training_script_uses_async_training_client_creation() -> None:
    """train_design2code_tinker.py must use ensure_training_client_async()."""
    source = Path("scripts/train_design2code_tinker.py").read_text()

    assert "ensure_training_client_async()" in source, (
        "Training script must call ensure_training_client_async() in async context"
    )
    assert "._ensure_training_client()" not in source, (
        "Do not call sync _ensure_training_client() from async training script"
    )

