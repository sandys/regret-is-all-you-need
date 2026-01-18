"""
Pydantic models for NodeManager API.
"""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class WorkerState(str, Enum):
    """State of a worker container."""

    PENDING = "pending"  # Requested but not yet started
    PULLING = "pulling"  # Pulling image
    STARTING = "starting"  # Container starting
    RUNNING = "running"  # Container running, Ray worker joined
    UNHEALTHY = "unhealthy"  # Container running but not responding
    STOPPING = "stopping"  # Being stopped
    STOPPED = "stopped"  # Stopped
    FAILED = "failed"  # Failed to start


class WorkerInfo(BaseModel):
    """Information about a worker container."""

    id: str = Field(..., description="Unique worker ID")
    container_id: Optional[str] = Field(None, description="Docker container ID")
    container_name: str = Field(..., description="Docker container name")
    image: str = Field(..., description="Docker image name")
    image_hash: str = Field(..., description="Short hash of image name for resource label")
    state: WorkerState = Field(default=WorkerState.PENDING)
    ray_resource: str = Field(..., description="Ray custom resource label (e.g., img:abc123)")

    created_at: datetime = Field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    last_health_check: Optional[datetime] = None

    # Stats
    memory_mb: float = 0.0
    cpu_percent: float = 0.0

    class Config:
        use_enum_values = True


class WorkerRequest(BaseModel):
    """Request to ensure workers for an image."""

    image: str = Field(..., description="Docker image name")
    count: int = Field(default=1, ge=0, le=10, description="Number of workers to ensure")
    force_pull: bool = Field(default=False, description="Force pull image even if exists")


class WorkerResponse(BaseModel):
    """Response after worker operation."""

    success: bool
    message: str
    workers: List[WorkerInfo] = Field(default_factory=list)


class HealthStatus(BaseModel):
    """Health status of NodeManager."""

    healthy: bool = True
    docker_connected: bool = False
    ray_connected: bool = False
    total_workers: int = 0
    running_workers: int = 0
    pending_workers: int = 0
    images_cached: int = 0
    uptime_seconds: float = 0.0
    last_reconcile: Optional[datetime] = None


class ReconcileRequest(BaseModel):
    """Request to force reconciliation."""

    drain_idle: bool = Field(default=False, description="Drain idle workers")
    cleanup_stopped: bool = Field(default=True, description="Remove stopped containers")


class ImageInfo(BaseModel):
    """Information about a cached Docker image."""

    name: str
    id: str
    size_mb: float
    created: datetime
    worker_count: int = 0  # Number of workers using this image
