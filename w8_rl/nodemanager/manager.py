"""
Core NodeManager logic for Docker container management.

This module contains the async Docker operations using aiodocker.
FastAPI routes in api.py call into this manager.
"""

import asyncio
import hashlib
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

import aiodocker
from aiodocker.exceptions import DockerError

from w8_rl.nodemanager.config import NodeManagerConfig
from w8_rl.nodemanager.models import (
    HealthStatus,
    ImageInfo,
    WorkerInfo,
    WorkerRequest,
    WorkerState,
)

logger = logging.getLogger(__name__)


class NodeManager:
    """
    Async Docker capacity manager for Ray workers.

    Manages Docker containers that join a Ray cluster as worker nodes.
    Each container gets a custom Ray resource label based on image hash,
    allowing Ray scheduler to place actors on specific image variants.
    """

    def __init__(self, config: Optional[NodeManagerConfig] = None):
        self.config = config or NodeManagerConfig.from_env()
        self._docker: Optional[aiodocker.Docker] = None
        self._started_at: datetime = datetime.utcnow()

        # State
        self._workers: Dict[str, WorkerInfo] = {}  # worker_id -> WorkerInfo
        self._image_pull_locks: Dict[str, asyncio.Lock] = {}  # image -> lock
        self._pull_semaphore = asyncio.Semaphore(self.config.max_concurrent_pulls)

        # Background tasks
        self._reconcile_task: Optional[asyncio.Task] = None
        self._event_task: Optional[asyncio.Task] = None
        self._state_save_task: Optional[asyncio.Task] = None
        self._last_reconcile: Optional[datetime] = None
        self._shutdown_event = asyncio.Event()

    @property
    def docker(self) -> aiodocker.Docker:
        """Get Docker client, raising if not connected."""
        if self._docker is None:
            raise RuntimeError("NodeManager not started - call start() first")
        return self._docker

    async def start(self) -> None:
        """Start the NodeManager and background tasks."""
        logger.info("Starting NodeManager...")

        # Connect to Docker
        self._docker = aiodocker.Docker()

        # Verify Docker connection
        try:
            await self._docker.version()
            logger.info("Connected to Docker daemon")
        except Exception as e:
            logger.error(f"Failed to connect to Docker: {e}")
            raise

        # Ensure network exists
        await self._ensure_network()

        # Load persisted state
        await self._load_state()

        # Start background tasks
        self._reconcile_task = asyncio.create_task(self._reconcile_loop())
        self._event_task = asyncio.create_task(self._event_watcher())
        if self.config.state_file:
            self._state_save_task = asyncio.create_task(self._state_save_loop())

        logger.info("NodeManager started")

    async def stop(self) -> None:
        """Stop the NodeManager and cleanup."""
        logger.info("Stopping NodeManager...")
        self._shutdown_event.set()

        # Cancel background tasks
        for task in [self._reconcile_task, self._event_task, self._state_save_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Save final state
        await self._save_state()

        # Close Docker connection
        if self._docker:
            await self._docker.close()
            self._docker = None

        logger.info("NodeManager stopped")

    def _image_hash(self, image: str) -> str:
        """Generate short hash for image name (used in Ray resource labels)."""
        return hashlib.sha256(image.encode()).hexdigest()[:8]

    def _make_resource_label(self, image: str) -> str:
        """Create Ray resource label for image (e.g., 'img:abc12345')."""
        return f"{self.config.resource_prefix}:{self._image_hash(image)}"

    async def _ensure_network(self) -> None:
        """Ensure Docker network exists for worker containers."""
        try:
            await self.docker.networks.get(self.config.docker_network)
            logger.debug(f"Network {self.config.docker_network} exists")
        except DockerError:
            logger.info(f"Creating network {self.config.docker_network}")
            await self.docker.networks.create({
                "Name": self.config.docker_network,
                "Driver": "bridge",
            })

    async def ensure_workers(self, request: WorkerRequest) -> List[WorkerInfo]:
        """
        Ensure N workers exist for the given image.

        This is idempotent - if workers already exist, only creates the delta.
        """
        image = request.image
        target_count = request.count

        # Find existing workers for this image
        existing = [w for w in self._workers.values()
                    if w.image == image and w.state not in (WorkerState.STOPPED, WorkerState.FAILED)]
        current_count = len(existing)

        logger.info(f"ensure_workers: image={image}, current={current_count}, target={target_count}")

        if target_count == current_count:
            return existing

        if target_count < current_count:
            # Scale down - stop excess workers
            to_stop = existing[target_count:]
            for worker in to_stop:
                await self._stop_worker(worker.id)
            return existing[:target_count]

        # Scale up - start new workers
        delta = target_count - current_count

        # Pull image if needed (with concurrency limit)
        await self._ensure_image(image, force_pull=request.force_pull)

        # Start new workers
        new_workers = []
        for _ in range(delta):
            worker = await self._start_worker(image)
            if worker:
                new_workers.append(worker)

        return existing + new_workers

    async def _ensure_image(self, image: str, force_pull: bool = False) -> None:
        """Ensure image is available locally, pulling if needed."""
        # Use per-image lock to avoid duplicate pulls
        if image not in self._image_pull_locks:
            self._image_pull_locks[image] = asyncio.Lock()

        async with self._image_pull_locks[image]:
            if not force_pull:
                try:
                    await self.docker.images.inspect(image)
                    logger.debug(f"Image {image} already exists")
                    return
                except DockerError:
                    pass  # Image doesn't exist, need to pull

            # Pull with semaphore to limit concurrent pulls
            async with self._pull_semaphore:
                logger.info(f"Pulling image {image}...")
                try:
                    await self.docker.images.pull(image)
                    logger.info(f"Pulled image {image}")
                except DockerError as e:
                    logger.error(f"Failed to pull image {image}: {e}")
                    raise

    async def _start_worker(self, image: str) -> Optional[WorkerInfo]:
        """Start a new worker container for the given image."""
        worker_id = str(uuid.uuid4())[:8]
        container_name = f"griddly-ray-worker-{self._image_hash(image)}-{worker_id}"
        ray_resource = self._make_resource_label(image)

        worker = WorkerInfo(
            id=worker_id,
            container_name=container_name,
            image=image,
            image_hash=self._image_hash(image),
            state=WorkerState.STARTING,
            ray_resource=ray_resource,
        )
        self._workers[worker_id] = worker

        try:
            # Configure container
            container_config = {
                "Image": image,
                "Cmd": [
                    "ray", "start",
                    "--address", self.config.ray_head_address,
                    "--resources", json.dumps({ray_resource: 1}),
                    "--block",
                ],
                "HostConfig": {
                    "NetworkMode": self.config.docker_network,
                    "ShmSize": 2 * 1024 * 1024 * 1024,  # 2GB shared memory for Ray
                },
                "Labels": {
                    "managed-by": "nodemanager",
                    "worker-id": worker_id,
                    "image-hash": self._image_hash(image),
                    "ray-resource": ray_resource,
                },
            }

            logger.info(f"Starting worker {worker_id} for image {image}")
            container = await self.docker.containers.create_or_replace(
                name=container_name,
                config=container_config,
            )
            await container.start()

            worker.container_id = container.id
            worker.state = WorkerState.RUNNING
            worker.started_at = datetime.utcnow()

            logger.info(f"Worker {worker_id} started: container={container.id[:12]}")
            return worker

        except DockerError as e:
            logger.error(f"Failed to start worker {worker_id}: {e}")
            worker.state = WorkerState.FAILED
            return None

    async def _stop_worker(self, worker_id: str, remove: bool = True) -> bool:
        """Stop a worker container."""
        worker = self._workers.get(worker_id)
        if not worker:
            logger.warning(f"Worker {worker_id} not found")
            return False

        if worker.state == WorkerState.STOPPED:
            return True

        worker.state = WorkerState.STOPPING

        try:
            if worker.container_id:
                container = await self.docker.containers.get(worker.container_id)
                await container.stop()
                if remove:
                    await container.delete()
                    worker.container_id = None

            worker.state = WorkerState.STOPPED
            logger.info(f"Worker {worker_id} stopped")
            return True

        except DockerError as e:
            logger.error(f"Failed to stop worker {worker_id}: {e}")
            worker.state = WorkerState.FAILED
            return False

    async def stop_workers_for_image(self, image: str) -> int:
        """Stop all workers for a given image."""
        workers = [w for w in self._workers.values() if w.image == image]
        stopped = 0
        for worker in workers:
            if await self._stop_worker(worker.id):
                stopped += 1
        return stopped

    async def get_workers(self, image: Optional[str] = None) -> List[WorkerInfo]:
        """Get all workers, optionally filtered by image."""
        workers = list(self._workers.values())
        if image:
            workers = [w for w in workers if w.image == image]
        return workers

    async def get_worker(self, worker_id: str) -> Optional[WorkerInfo]:
        """Get a specific worker by ID."""
        return self._workers.get(worker_id)

    async def get_health(self) -> HealthStatus:
        """Get health status of NodeManager."""
        docker_connected = False
        ray_connected = False

        try:
            await self.docker.version()
            docker_connected = True
        except Exception:
            pass

        # TODO: Check Ray connection via GCS client
        ray_connected = True  # Assume true for now

        workers = list(self._workers.values())
        running = [w for w in workers if w.state == WorkerState.RUNNING]
        pending = [w for w in workers if w.state in (WorkerState.PENDING, WorkerState.STARTING, WorkerState.PULLING)]

        # Count cached images
        try:
            images = await self.docker.images.list()
            images_cached = len(images)
        except Exception:
            images_cached = 0

        uptime = (datetime.utcnow() - self._started_at).total_seconds()

        return HealthStatus(
            healthy=docker_connected and ray_connected,
            docker_connected=docker_connected,
            ray_connected=ray_connected,
            total_workers=len(workers),
            running_workers=len(running),
            pending_workers=len(pending),
            images_cached=images_cached,
            uptime_seconds=uptime,
            last_reconcile=self._last_reconcile,
        )

    async def get_images(self) -> List[ImageInfo]:
        """Get list of cached Docker images."""
        try:
            images = await self.docker.images.list()
            result = []
            for img in images:
                info = await img.show()
                tags = info.get("RepoTags", [])
                if not tags or tags[0] == "<none>:<none>":
                    continue

                name = tags[0]
                worker_count = len([w for w in self._workers.values()
                                   if w.image == name and w.state == WorkerState.RUNNING])

                result.append(ImageInfo(
                    name=name,
                    id=info["Id"][:12],
                    size_mb=info.get("Size", 0) / (1024 * 1024),
                    created=datetime.fromisoformat(info["Created"].replace("Z", "+00:00")),
                    worker_count=worker_count,
                ))
            return result
        except Exception as e:
            logger.error(f"Failed to list images: {e}")
            return []

    async def reconcile(self, drain_idle: bool = False, cleanup_stopped: bool = True) -> None:
        """
        Reconcile desired state with actual Docker state.

        - Updates worker states based on container status
        - Optionally drains idle workers
        - Optionally cleans up stopped containers
        """
        logger.debug("Starting reconciliation...")

        try:
            # Get all managed containers
            containers = await self.docker.containers.list(
                all=True,
                filters={"label": ["managed-by=nodemanager"]},
            )

            container_map = {}
            for container in containers:
                info = await container.show()
                labels = info.get("Config", {}).get("Labels", {})
                worker_id = labels.get("worker-id")
                if worker_id:
                    container_map[worker_id] = (container, info)

            # Update worker states
            for worker_id, worker in list(self._workers.items()):
                if worker_id in container_map:
                    container, info = container_map[worker_id]
                    status = info.get("State", {}).get("Status", "unknown")

                    if status == "running":
                        worker.state = WorkerState.RUNNING
                    elif status == "exited":
                        worker.state = WorkerState.STOPPED
                        if cleanup_stopped:
                            await container.delete()
                            del self._workers[worker_id]
                    elif status == "created":
                        worker.state = WorkerState.STARTING
                else:
                    # Container doesn't exist
                    if worker.state not in (WorkerState.PENDING, WorkerState.STOPPED):
                        logger.warning(f"Worker {worker_id} container missing, marking stopped")
                        worker.state = WorkerState.STOPPED
                        if cleanup_stopped:
                            del self._workers[worker_id]

            # Clean up orphaned containers (managed but not in our state)
            known_ids = {w.container_id for w in self._workers.values() if w.container_id}
            for container in containers:
                if container.id not in known_ids:
                    logger.info(f"Removing orphaned container {container.id[:12]}")
                    try:
                        await container.stop()
                        await container.delete()
                    except DockerError:
                        pass

            self._last_reconcile = datetime.utcnow()
            logger.debug("Reconciliation complete")

        except Exception as e:
            logger.error(f"Reconciliation failed: {e}")

    async def _reconcile_loop(self) -> None:
        """Background task that periodically reconciles state."""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(self.config.health_check_interval_s)
                await self.reconcile()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Reconcile loop error: {e}")

    async def _event_watcher(self) -> None:
        """Watch Docker events and update worker states."""
        while not self._shutdown_event.is_set():
            try:
                async for event in self.docker.events.subscribe():
                    if self._shutdown_event.is_set():
                        break

                    if event.get("Type") != "container":
                        continue

                    action = event.get("Action", "")
                    actor = event.get("Actor", {})
                    attributes = actor.get("Attributes", {})

                    if attributes.get("managed-by") != "nodemanager":
                        continue

                    worker_id = attributes.get("worker-id")
                    if not worker_id or worker_id not in self._workers:
                        continue

                    worker = self._workers[worker_id]

                    if action == "start":
                        worker.state = WorkerState.RUNNING
                        worker.started_at = datetime.utcnow()
                        logger.info(f"Worker {worker_id} started")
                    elif action == "stop":
                        worker.state = WorkerState.STOPPED
                        logger.info(f"Worker {worker_id} stopped")
                    elif action == "die":
                        worker.state = WorkerState.FAILED
                        logger.warning(f"Worker {worker_id} died")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Event watcher error: {e}")
                await asyncio.sleep(5)  # Back off on errors

    async def _load_state(self) -> None:
        """Load persisted state from disk."""
        if not self.config.state_file or not self.config.state_file.exists():
            return

        try:
            data = json.loads(self.config.state_file.read_text())
            for worker_data in data.get("workers", []):
                worker = WorkerInfo(**worker_data)
                self._workers[worker.id] = worker
            logger.info(f"Loaded {len(self._workers)} workers from state file")
        except Exception as e:
            logger.warning(f"Failed to load state: {e}")

    async def _save_state(self) -> None:
        """Save state to disk."""
        if not self.config.state_file:
            return

        try:
            data = {
                "workers": [w.model_dump() for w in self._workers.values()],
                "saved_at": datetime.utcnow().isoformat(),
            }
            self.config.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.config.state_file.write_text(json.dumps(data, indent=2, default=str))
            logger.debug("State saved")
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    async def _state_save_loop(self) -> None:
        """Background task that periodically saves state."""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(self.config.state_save_interval_s)
                await self._save_state()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"State save loop error: {e}")


# Global manager instance (created by api.py on startup)
_manager: Optional[NodeManager] = None


def get_manager() -> NodeManager:
    """Get the global NodeManager instance."""
    if _manager is None:
        raise RuntimeError("NodeManager not initialized")
    return _manager


async def init_manager(config: Optional[NodeManagerConfig] = None) -> NodeManager:
    """Initialize and start the global NodeManager."""
    global _manager
    _manager = NodeManager(config)
    await _manager.start()
    return _manager


async def shutdown_manager() -> None:
    """Shutdown the global NodeManager."""
    global _manager
    if _manager:
        await _manager.stop()
        _manager = None
