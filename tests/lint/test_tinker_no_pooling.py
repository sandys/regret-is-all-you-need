"""
Lint test: EnvGroupBuilder must not support actor pooling.

Tinker envs are single-use (fresh EnvActor per episode).
No pooling or reuse is allowed.
"""

from pathlib import Path


def test_no_env_actor_pool():
    """EnvGroupBuilder must not support actor pooling."""
    source = Path("w8_rl/tinker/dataset.py").read_text()

    # Must NOT have pool-related code (actual variables/functions, not doc mentions)
    assert "env_actor_pool" not in source, (
        "EnvGroupBuilder must not use actor pools (single-use policy)"
    )
    assert "_actor_pool" not in source, (
        "EnvGroupBuilder must not define actor pools"
    )

    # Check for pool-related function calls (not docstring mentions)
    import re
    # Look for pool.get(), pool.release(), or similar patterns
    pool_patterns = [
        r"\.get_actor\(",
        r"\.release_actor\(",
        r"pool\.get\(",
        r"pool\.put\(",
    ]
    for pattern in pool_patterns:
        assert not re.search(pattern, source), (
            f"EnvGroupBuilder must not use actor pooling pattern: {pattern}"
        )
