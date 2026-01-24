"""
Lint test to ensure Tinker inline image handling is gated.
"""

from pathlib import Path


def test_tinker_renderer_inline_images_env():
    path = Path(__file__).parent.parent.parent / "w8_rl" / "tinker" / "renderer.py"
    source = path.read_text()

    assert "W8RL_D2C_INLINE_IMAGES" in source, (
        "Tinker renderer must gate inline images with W8RL_D2C_INLINE_IMAGES"
    )


def test_tinker_runner_sets_inline_images_env():
    script = Path(__file__).parent.parent.parent / "scripts" / "run_design2code_tinker.sh"
    source = script.read_text()

    assert "W8RL_D2C_INLINE_IMAGES" in source, (
        "run_design2code_tinker.sh must pass W8RL_D2C_INLINE_IMAGES into ray-worker"
    )
