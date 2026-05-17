"""
Configuration settings for NodeManager.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class NodeManagerConfig:
    """Configuration for NodeManager daemon."""

    # API settings
    host: str = "0.0.0.0"
    port: int = 8300

    # Docker settings
    docker_socket: str = "/var/run/docker.sock"
    docker_network: str = "griddly-ray-w8-rl"

    # Ray settings
    ray_head_address: str = "griddly-ray-head:6379"

    # Worker settings
    max_workers: int = 10
    max_concurrent_pulls: int = 2
    worker_idle_timeout_s: int = 300  # 5 minutes
    worker_startup_timeout_s: int = 120

    # State persistence
    state_file: Optional[Path] = None
    state_save_interval_s: int = 30

    # Resource labels
    resource_prefix: str = "img"  # Workers get resources like {"img:abc123": 1}

    # Health check
    health_check_interval_s: int = 30

    @classmethod
    def from_env(cls) -> "NodeManagerConfig":
        """Load configuration from environment variables."""
        return cls(
            host=os.getenv("NODEMANAGER_HOST", "0.0.0.0"),
            port=int(os.getenv("NODEMANAGER_PORT", "8300")),
            docker_socket=os.getenv("DOCKER_SOCKET", "/var/run/docker.sock"),
            docker_network=os.getenv("DOCKER_NETWORK", "griddly-ray-w8-rl"),
            ray_head_address=os.getenv("RAY_HEAD_ADDRESS", "griddly-ray-head:6379"),
            max_workers=int(os.getenv("MAX_WORKERS", "10")),
            max_concurrent_pulls=int(os.getenv("MAX_CONCURRENT_PULLS", "2")),
            worker_idle_timeout_s=int(os.getenv("WORKER_IDLE_TIMEOUT", "300")),
            worker_startup_timeout_s=int(os.getenv("WORKER_STARTUP_TIMEOUT", "120")),
            state_file=Path(os.getenv("STATE_FILE")) if os.getenv("STATE_FILE") else None,
            state_save_interval_s=int(os.getenv("STATE_SAVE_INTERVAL", "30")),
            resource_prefix=os.getenv("RESOURCE_PREFIX", "img"),
            health_check_interval_s=int(os.getenv("HEALTH_CHECK_INTERVAL", "30")),
        )


# Global config instance (loaded on import)
config = NodeManagerConfig.from_env()
