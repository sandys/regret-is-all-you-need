"""
Lint test: await_ray helper must enforce timeout.

All Ray calls should go through await_ray() with proper timeout handling.
"""

from pathlib import Path


def test_await_ray_has_timeout():
    """await_ray helper must enforce timeout."""
    source = Path("w8_rl/tinker/ray_utils.py").read_text()

    # Must have timeout parameter
    assert "timeout" in source, (
        "await_ray() must have timeout parameter"
    )

    # Must use asyncio.wait_for for timeout enforcement
    assert "wait_for" in source, (
        "await_ray() must use asyncio.wait_for for timeout enforcement"
    )

    # Should have DEFAULT_RAY_TIMEOUT_S constant
    assert "DEFAULT_RAY_TIMEOUT_S" in source, (
        "ray_utils should define DEFAULT_RAY_TIMEOUT_S constant"
    )
