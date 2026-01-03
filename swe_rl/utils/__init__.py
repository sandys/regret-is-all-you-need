"""Utility modules for SWE-RL."""

from .docker_labels import (
    COMPOSE_PROJECT,
    SERVICE_TASK_GOLD,
    SERVICE_TASK_BUGGY,
    SERVICE_TASK_FIXED,
    SERVICE_TASK_RUNNER,
    SERVICE_SANDBOX,
    get_compose_labels,
    get_task_container_labels,
)

from .session import (
    generate_session_id,
    get_session_id,
    set_session_id,
    get_session_output_dir,
    get_latest_session_dir,
    cleanup_old_sessions,
)

__all__ = [
    # Docker labels
    "COMPOSE_PROJECT",
    "SERVICE_TASK_GOLD",
    "SERVICE_TASK_BUGGY",
    "SERVICE_TASK_FIXED",
    "SERVICE_TASK_RUNNER",
    "SERVICE_SANDBOX",
    "get_compose_labels",
    "get_task_container_labels",
    # Session utilities
    "generate_session_id",
    "get_session_id",
    "set_session_id",
    "get_session_output_dir",
    "get_latest_session_dir",
    "cleanup_old_sessions",
]
