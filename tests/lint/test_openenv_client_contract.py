"""Lint rule: OpenEnv client must satisfy openenv-core abstract base."""

import pytest


def test_openenv_client_instantiable_with_openenv_core():
    """W8RLEnvClient must implement HTTPEnvClient abstract methods."""
    pytest.importorskip("openenv_core")
    from w8_rl.openenv.client import W8RLEnvClient

    # Should not raise TypeError for abstract methods
    client = W8RLEnvClient(base_url="http://localhost:8000")
    assert client is not None
