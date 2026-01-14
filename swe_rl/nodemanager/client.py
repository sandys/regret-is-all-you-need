"""
HTTP client for NodeManager daemon.

This client is used by RolloutCoordinator and other components to
communicate with the NodeManager daemon via HTTP.

Usage:
    from swe_rl.nodemanager.client import NodeManagerClient

    client = NodeManagerClient()  # Uses NODEMANAGER_URL env var
    client = NodeManagerClient("http://localhost:8300")  # Explicit URL

    # Ensure workers
    workers = client.ensure_workers("myimage:latest", count=2)

    # List workers
    workers = client.list_workers()

    # Health check
    health = client.health()
"""

import logging
import os
from typing import List, Optional

import httpx

from swe_rl.nodemanager.models import HealthStatus, ImageInfo, WorkerInfo

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 60.0  # Longer timeout for operations like image pulls


class NodeManagerClient:
    """
    Synchronous HTTP client for NodeManager daemon.

    Thread-safe and suitable for use in Ray actors or the coordinator.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT):
        """
        Initialize client.

        Args:
            base_url: NodeManager URL (default: NODEMANAGER_URL env var or http://localhost:8300)
            timeout: Request timeout in seconds
        """
        self.base_url = base_url or os.environ.get("NODEMANAGER_URL", "http://localhost:8300")
        self.timeout = timeout
        self._client: Optional[httpx.Client] = None

    def _get_client(self) -> httpx.Client:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
        return self._client

    def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            self._client.close()
            self._client = None

    def __enter__(self) -> "NodeManagerClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def health(self) -> HealthStatus:
        """
        Get NodeManager health status.

        Returns:
            HealthStatus with docker/ray connection status and worker counts
        """
        response = self._get_client().get("/health")
        response.raise_for_status()
        return HealthStatus(**response.json())

    def is_healthy(self) -> bool:
        """Check if NodeManager is healthy (convenience method)."""
        try:
            return self.health().healthy
        except Exception:
            return False

    def list_workers(self, image: Optional[str] = None) -> List[WorkerInfo]:
        """
        List all workers, optionally filtered by image.

        Args:
            image: Filter by image name (optional)

        Returns:
            List of WorkerInfo objects
        """
        params = {}
        if image:
            params["image"] = image

        response = self._get_client().get("/workers", params=params)
        response.raise_for_status()
        return [WorkerInfo(**w) for w in response.json()]

    def get_worker(self, worker_id: str) -> Optional[WorkerInfo]:
        """
        Get a specific worker by ID.

        Args:
            worker_id: Worker ID

        Returns:
            WorkerInfo or None if not found
        """
        try:
            response = self._get_client().get(f"/workers/{worker_id}")
            response.raise_for_status()
            return WorkerInfo(**response.json())
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            raise

    def ensure_workers(
        self,
        image: str,
        count: int = 1,
        force_pull: bool = False,
    ) -> List[WorkerInfo]:
        """
        Ensure N workers exist for the given image.

        This is idempotent:
        - If fewer workers exist, creates more
        - If more workers exist, stops excess
        - If exact count exists, does nothing

        Args:
            image: Docker image name
            count: Number of workers to ensure (0 to stop all)
            force_pull: Force pull image even if cached

        Returns:
            List of WorkerInfo for all workers of this image
        """
        response = self._get_client().post(
            "/workers",
            json={"image": image, "count": count, "force_pull": force_pull},
        )
        response.raise_for_status()
        data = response.json()

        if not data["success"]:
            raise RuntimeError(f"Failed to ensure workers: {data['message']}")

        return [WorkerInfo(**w) for w in data["workers"]]

    def stop_worker(self, worker_id: str) -> bool:
        """
        Stop a specific worker.

        Args:
            worker_id: Worker ID to stop

        Returns:
            True if stopped successfully
        """
        response = self._get_client().delete(f"/workers/{worker_id}")
        response.raise_for_status()
        return response.json()["success"]

    def stop_workers_for_image(self, image: str) -> int:
        """
        Stop all workers for a specific image.

        Args:
            image: Image name

        Returns:
            Number of workers stopped
        """
        response = self._get_client().delete("/workers", params={"image": image})
        response.raise_for_status()
        data = response.json()
        # Extract count from message like "Stopped 3 workers for image"
        return len(data.get("workers", []))

    def reconcile(self, drain_idle: bool = False, cleanup_stopped: bool = True) -> None:
        """
        Force reconciliation of worker state with Docker.

        Args:
            drain_idle: Also drain idle workers
            cleanup_stopped: Remove stopped containers
        """
        response = self._get_client().post(
            "/reconcile",
            json={"drain_idle": drain_idle, "cleanup_stopped": cleanup_stopped},
        )
        response.raise_for_status()

    def list_images(self) -> List[ImageInfo]:
        """
        List cached Docker images.

        Returns:
            List of ImageInfo objects
        """
        response = self._get_client().get("/images")
        response.raise_for_status()
        return [ImageInfo(**img) for img in response.json()]


class AsyncNodeManagerClient:
    """
    Async HTTP client for NodeManager daemon.

    For use in async contexts like FastAPI or async Ray actors.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT):
        self.base_url = base_url or os.environ.get("NODEMANAGER_URL", "http://localhost:8300")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> "AsyncNodeManagerClient":
        return self

    async def __aexit__(self, *args) -> None:
        await self.close()

    async def health(self) -> HealthStatus:
        client = await self._get_client()
        response = await client.get("/health")
        response.raise_for_status()
        return HealthStatus(**response.json())

    async def is_healthy(self) -> bool:
        try:
            health = await self.health()
            return health.healthy
        except Exception:
            return False

    async def list_workers(self, image: Optional[str] = None) -> List[WorkerInfo]:
        params = {}
        if image:
            params["image"] = image

        client = await self._get_client()
        response = await client.get("/workers", params=params)
        response.raise_for_status()
        return [WorkerInfo(**w) for w in response.json()]

    async def ensure_workers(
        self,
        image: str,
        count: int = 1,
        force_pull: bool = False,
    ) -> List[WorkerInfo]:
        client = await self._get_client()
        response = await client.post(
            "/workers",
            json={"image": image, "count": count, "force_pull": force_pull},
        )
        response.raise_for_status()
        data = response.json()

        if not data["success"]:
            raise RuntimeError(f"Failed to ensure workers: {data['message']}")

        return [WorkerInfo(**w) for w in data["workers"]]

    async def stop_worker(self, worker_id: str) -> bool:
        client = await self._get_client()
        response = await client.delete(f"/workers/{worker_id}")
        response.raise_for_status()
        return response.json()["success"]

    async def reconcile(self, drain_idle: bool = False, cleanup_stopped: bool = True) -> None:
        client = await self._get_client()
        response = await client.post(
            "/reconcile",
            json={"drain_idle": drain_idle, "cleanup_stopped": cleanup_stopped},
        )
        response.raise_for_status()
