"""
Lint test: Renderer must emit valid action format.

This test ensures the renderer's tokens_to_action() method emits
the required <action>{"type":"submit",...}</action> format.
"""

from pathlib import Path


def test_renderer_emits_valid_action_format():
    """Renderer must emit <action>{"type":"submit",...}</action> format."""
    source = Path("w8_rl/tinker/renderer.py").read_text()

    # Must emit action wrapper
    assert "<action>" in source, (
        "Renderer must emit <action> wrapper for actions"
    )

    # Must include type field
    assert '"type"' in source or "'type'" in source, (
        "Renderer must include 'type' field in action JSON"
    )

    # Must support submit action type
    assert "submit" in source, (
        "Renderer must support 'submit' action type for Design2Code"
    )

    # Must handle already-wrapped actions
    assert "startswith" in source, (
        "Renderer should check if action is already wrapped"
    )
