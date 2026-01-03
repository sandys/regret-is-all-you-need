"""Docker Compose label utilities.

Adds labels to dynamically created containers so docker compose down
properly cleans them up.
"""

# Project name must match docker-compose project (directory name by default)
COMPOSE_PROJECT = "swe-rl"

# Service names for different container types
SERVICE_TASK_GOLD = "task-gold"
SERVICE_TASK_BUGGY = "task-buggy"
SERVICE_TASK_FIXED = "task-fixed"
SERVICE_TASK_RUNNER = "task-runner"
SERVICE_SANDBOX = "sandbox"


def get_compose_labels(service_name: str = SERVICE_TASK_RUNNER) -> dict:
    """Get Docker Compose labels for dynamic containers.

    Adding these labels makes docker compose down recognize and stop
    containers created dynamically via the Docker SDK.

    Args:
        service_name: Logical service name for this container type

    Returns:
        Dict of labels to pass to containers.run()
    """
    return {
        "com.docker.compose.project": COMPOSE_PROJECT,
        "com.docker.compose.service": service_name,
        "com.docker.compose.oneoff": "False",
    }


def get_task_container_labels(task_type: str) -> dict:
    """Get labels for task containers (gold/buggy/fixed).

    Args:
        task_type: One of "gold", "buggy", "fixed"

    Returns:
        Dict of labels
    """
    service_map = {
        "gold": SERVICE_TASK_GOLD,
        "buggy": SERVICE_TASK_BUGGY,
        "fixed": SERVICE_TASK_FIXED,
    }
    service = service_map.get(task_type, SERVICE_TASK_RUNNER)
    return get_compose_labels(service)
