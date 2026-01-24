"""
Lint test: TinkerEnvAdapter must wrap EnvActor directly.

This test ensures the adapter uses EnvActor's external sync API
(reset_external, step_external) directly, not through SkyRL layer.
"""

from pathlib import Path


def test_tinker_env_adapter_wraps_envactor_directly():
    """TinkerEnvAdapter must wrap EnvActor directly, not through SkyRL."""
    source = Path("w8_rl/tinker/env_adapter.py").read_text()

    # Must use EnvActor external API
    assert "reset_external" in source, (
        "TinkerEnvAdapter must call EnvActor.reset_external"
    )
    assert "step_external" in source, (
        "TinkerEnvAdapter must call EnvActor.step_external"
    )

    # Must NOT import or use SkyRL classes (docstring mentions are OK)
    # Check for actual imports or class instantiation
    assert "from w8_rl.skyrl" not in source or "RayBackedTextEnv" not in source.split("import")[-1], (
        "TinkerEnvAdapter must not import RayBackedTextEnv"
    )
    assert "RayBackedTextEnv(" not in source, (
        "TinkerEnvAdapter must not instantiate RayBackedTextEnv"
    )
    assert "BaseTextEnv(" not in source, (
        "TinkerEnvAdapter must not instantiate BaseTextEnv"
    )

    # Should use await_ray helper
    assert "await_ray" in source, (
        "TinkerEnvAdapter should use await_ray() helper for Ray calls"
    )
