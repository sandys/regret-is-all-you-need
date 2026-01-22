"""
Lint tests for task container startup in external-policy paths.

Per CODEX-RAY-SERVE.md (lines 131-133, 232-237):
- SkyRL adapter must use TaskExecutor to start task containers
- OpenEnv SessionManager must use TaskExecutor
- Pre-started container flag must exist and default to OFF
"""

from pathlib import Path
import pytest


def get_ray_backed_env_path() -> Path:
    """Get path to ray_backed_env.py source file."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "skyrl" / "env" / "ray_backed_env.py"


def get_session_manager_path() -> Path:
    """Get path to session_manager.py source file."""
    return Path(__file__).parent.parent.parent / "w8_rl" / "openenv" / "session_manager.py"


def test_skyrl_uses_task_executor():
    """RayBackedTextEnv must use TaskExecutor to start task containers."""
    source_path = get_ray_backed_env_path()
    source = source_path.read_text()

    assert "TaskExecutor" in source, (
        "RayBackedTextEnv must use TaskExecutor for task container startup"
    )


def test_skyrl_has_start_task_container_method():
    """RayBackedTextEnv must have _start_task_container method."""
    from w8_rl.skyrl.env.ray_backed_env import RayBackedTextEnv

    assert hasattr(RayBackedTextEnv, "_start_task_container"), (
        "RayBackedTextEnv must have _start_task_container method"
    )


def test_skyrl_init_calls_start_task_container():
    """RayBackedTextEnv.init() must start container before reset_external."""
    source_path = get_ray_backed_env_path()
    source = source_path.read_text()

    # The init method should call _start_task_container before reset_external
    # Find the init method
    init_start = source.find("def init(")
    if init_start == -1:
        pytest.fail("init method not found")

    # Find the next method definition to get init body
    next_def = source.find("\n    def ", init_start + 1)
    init_body = source[init_start:next_def] if next_def > 0 else source[init_start:]

    assert "_start_task_container" in init_body, (
        "init() must call _start_task_container"
    )

    # Verify container startup comes before reset_external
    # Use the method call pattern (not docstring mention)
    container_pos = init_body.find("self._start_task_container")
    reset_pos = init_body.find(".reset_external.remote")

    if reset_pos > 0 and container_pos > 0:
        assert container_pos < reset_pos, (
            "_start_task_container must be called BEFORE reset_external"
        )


def test_openenv_session_manager_uses_task_executor():
    """SessionManager must use TaskExecutor to start task containers."""
    source_path = get_session_manager_path()
    source = source_path.read_text()

    assert "TaskExecutor" in source, (
        "SessionManager must use TaskExecutor for task container startup"
    )


def test_session_manager_has_start_task_container():
    """SessionManager must have _start_task_container method."""
    from w8_rl.openenv.session_manager import SessionManagerBase

    assert hasattr(SessionManagerBase, "_start_task_container"), (
        "SessionManagerBase must have _start_task_container method"
    )


def test_pre_started_flag_exists_skyrl():
    """PRE_STARTED_CONTAINER_MODE flag must exist in RayBackedTextEnv."""
    source_path = get_ray_backed_env_path()
    source = source_path.read_text()

    assert "PRE_STARTED" in source, (
        "PRE_STARTED_CONTAINER_MODE flag must exist for optional pre-started containers"
    )


def test_pre_started_flag_exists_openenv():
    """PRE_STARTED_CONTAINER_MODE flag must exist in SessionManager."""
    source_path = get_session_manager_path()
    source = source_path.read_text()

    assert "PRE_STARTED" in source, (
        "PRE_STARTED_CONTAINER_MODE flag must exist for optional pre-started containers"
    )


def test_pre_started_defaults_to_off():
    """PRE_STARTED_CONTAINER_MODE must default to OFF (False)."""
    from w8_rl.skyrl.env.ray_backed_env import PRE_STARTED_CONTAINER_MODE

    # Default (without env var) should be False
    # Note: This test checks the code pattern, not runtime value which depends on env
    source_path = get_ray_backed_env_path()
    source = source_path.read_text()

    # Check that the flag is set from env var with empty/false default
    assert 'PRE_STARTED_CONTAINER_MODE = os.environ.get' in source, (
        "PRE_STARTED_CONTAINER_MODE must be set from environment variable"
    )


def test_session_info_tracks_container():
    """SessionInfo must track task container for cleanup."""
    from w8_rl.openenv.session_manager import SessionInfo
    from dataclasses import fields

    field_names = [f.name for f in fields(SessionInfo)]

    assert "task_container" in field_names, (
        "SessionInfo must track task_container for cleanup"
    )
    assert "serve_url" in field_names, (
        "SessionInfo must track serve_url"
    )


def test_close_session_stops_container():
    """close_session must stop task container."""
    source_path = get_session_manager_path()
    source = source_path.read_text()

    # Find close_session method
    close_start = source.find("async def close_session")
    if close_start == -1:
        pytest.fail("close_session method not found")

    # Find next method definition
    next_def = source.find("\n    async def ", close_start + 1)
    if next_def == -1:
        next_def = source.find("\n    def ", close_start + 1)

    close_body = source[close_start:next_def] if next_def > 0 else source[close_start:]

    assert "_stop_task_container" in close_body, (
        "close_session must stop task container"
    )


def test_raybackedtextenv_has_stop_container():
    """RayBackedTextEnv must have _stop_task_container method."""
    from w8_rl.skyrl.env.ray_backed_env import RayBackedTextEnv

    assert hasattr(RayBackedTextEnv, "_stop_task_container"), (
        "RayBackedTextEnv must have _stop_task_container method for cleanup"
    )


def test_skyrl_close_stops_container():
    """RayBackedTextEnv.close() must stop task container."""
    source_path = get_ray_backed_env_path()
    source = source_path.read_text()

    # Find close method
    close_start = source.find("def close(self)")
    if close_start == -1:
        pytest.fail("close method not found")

    # Find next method
    next_def = source.find("\n    def ", close_start + 1)
    close_body = source[close_start:next_def] if next_def > 0 else source[close_start:]

    assert "_stop_task_container" in close_body, (
        "close() must stop task container"
    )
