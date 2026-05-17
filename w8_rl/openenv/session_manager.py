"""
Session Manager for OpenEnv/SkyRL interfaces.

Maps session IDs to EnvActor handles. Runs as a Ray actor for distributed access.

Per CODEX-RAY-SERVE.md:
- SessionManager is a Ray Actor
- Maps session_id → EnvActor handle
- Provides TTL-based cleanup for leaked sessions
- Thread-safe via Ray's actor model
- Starts task containers via TaskExecutor before reset
"""

import asyncio
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

import ray

from w8_rl.rollout.config import RolloutConfig

if TYPE_CHECKING:
    from w8_rl.rollout.env_actor import EnvActorBase
    import docker

logger = logging.getLogger(__name__)

# Environment variable to enable pre-started container mode (default OFF)
PRE_STARTED_CONTAINER_MODE = os.environ.get("W8RL_PRE_STARTED_CONTAINERS", "").lower() in ("1", "true", "yes")


# Default session TTL: 1 hour
DEFAULT_SESSION_TTL_S = 3600

# Cleanup interval: 5 minutes
CLEANUP_INTERVAL_S = 300

# Task container readiness timeout and poll interval
TASK_START_TIMEOUT_S = float(os.getenv("W8RL_OPENENV_TASK_START_TIMEOUT_S", "30"))
TASK_START_POLL_S = float(os.getenv("W8RL_OPENENV_TASK_START_POLL_S", "0.5"))

# Max idle actors to retain in pool
MAX_IDLE_ACTORS = int(os.getenv("W8RL_OPENENV_MAX_IDLE_ACTORS", "4"))


@dataclass
class SessionInfo:
    """Information about an active session."""

    session_id: str
    env_actor_handle: "ray.actor.ActorHandle"
    task_id: str
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    epoch: int = 0
    step_id: int = 0
    # Task container tracking
    serve_url: Optional[str] = None
    serve_port: int = 3000
    task_container: Optional[Any] = None  # docker.models.containers.Container

    def touch(self) -> None:
        """Update last activity timestamp."""
        self.last_activity = time.time()

    def is_expired(self, ttl_s: float) -> bool:
        """Check if session has exceeded TTL."""
        return (time.time() - self.last_activity) > ttl_s


class SessionManagerBase:
    """
    Base class for session management.

    Manages mapping from session_id to EnvActor handles.
    Can be used directly for testing or wrapped as Ray actor.
    """

    def __init__(
        self,
        config: Optional[RolloutConfig] = None,
        session_ttl_s: float = DEFAULT_SESSION_TTL_S,
        docker_network: str = "griddly-ray-w8-rl",
    ):
        """
        Initialize session manager.

        Args:
            config: RolloutConfig for creating EnvActors
            session_ttl_s: Session timeout in seconds
            docker_network: Docker network for task containers
        """
        self.config = config or RolloutConfig()
        self.session_ttl_s = session_ttl_s
        self._docker_network = docker_network
        self._task_start_timeout_s = TASK_START_TIMEOUT_S
        self._task_start_poll_s = TASK_START_POLL_S
        self._max_idle_actors = MAX_IDLE_ACTORS

        # Session storage: session_id → SessionInfo
        self._sessions: Dict[str, SessionInfo] = {}

        # EnvActor pool (for reuse)
        self._idle_actors: list = []
        self._next_env_id = 0

        # Cleanup task
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False

    async def start(self) -> None:
        """Start background cleanup task."""
        if self._running:
            return
        self._running = True
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("SessionManager started")

    async def stop(self) -> None:
        """Stop background cleanup and close all sessions."""
        self._running = False
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None

        # Close all sessions
        for session_id in list(self._sessions.keys()):
            await self.close_session(session_id)

        logger.info("SessionManager stopped")

    async def create_session(
        self,
        task_id: str,
        task_payload: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Create a new session for a task.

        Per CODEX-RAY-SERVE.md: Starts task container before creating session.

        Args:
            task_id: Task identifier
            task_payload: Optional task configuration

        Returns:
            session_id: Unique session identifier
        """
        session_id = str(uuid.uuid4())
        task_payload = task_payload or {}

        # Start task container (Gap 3+4: before reset_external)
        serve_url = None
        serve_port = 3000
        task_container = None

        try:
            if PRE_STARTED_CONTAINER_MODE:
                # Pre-started mode: require serve_url in payload
                serve_url = task_payload.get("serve_url")
                serve_port = int(task_payload.get("serve_port", 3000))
                if not serve_url:
                    raise ValueError(
                        "Pre-started container mode requires serve_url in task payload. "
                        "Set W8RL_PRE_STARTED_CONTAINERS=false or provide serve_url."
                    )
                logger.info(f"Using pre-started container at {serve_url}")
            else:
                # Normal mode: start task container via TaskExecutor
                serve_url, serve_port, task_container = await self._start_task_container(task_id)

            # Get or create EnvActor
            env_actor = await self._get_or_create_actor()
        except Exception:
            if task_container:
                try:
                    await self._stop_task_container(task_container)
                except Exception:
                    pass
            raise

        # Create session info
        session = SessionInfo(
            session_id=session_id,
            env_actor_handle=env_actor,
            task_id=task_id,
            serve_url=serve_url,
            serve_port=serve_port,
            task_container=task_container,
        )

        self._sessions[session_id] = session

        logger.info(f"Created session {session_id} for task {task_id} (serve_url={serve_url})")
        return session_id

    async def get_session(self, session_id: str) -> Optional[SessionInfo]:
        """
        Get session info by ID.

        Args:
            session_id: Session identifier

        Returns:
            SessionInfo if exists, None otherwise
        """
        session = self._sessions.get(session_id)
        if session:
            session.touch()
        return session

    async def get_session_info(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get serializable session info (safe for Ray return).

        Returns a dict without non-serializable fields like task_container.
        """
        session = await self.get_session(session_id)
        if not session:
            return None
        return {
            "session_id": session.session_id,
            "task_id": session.task_id,
            "epoch": session.epoch,
            "step_id": session.step_id,
            "serve_url": session.serve_url,
            "serve_port": session.serve_port,
            "created_at": session.created_at,
            "last_activity": session.last_activity,
        }

    async def get_actor(self, session_id: str) -> Optional["ray.actor.ActorHandle"]:
        """
        Get EnvActor handle for session.

        Args:
            session_id: Session identifier

        Returns:
            EnvActor handle if session exists, None otherwise
        """
        session = await self.get_session(session_id)
        if session:
            return session.env_actor_handle
        return None

    async def update_session(
        self,
        session_id: str,
        epoch: int,
        step_id: int,
    ) -> None:
        """
        Update session epoch/step_id.

        Args:
            session_id: Session identifier
            epoch: Current epoch
            step_id: Current step ID
        """
        session = self._sessions.get(session_id)
        if session:
            session.epoch = epoch
            session.step_id = step_id
            session.touch()

    async def close_session(self, session_id: str) -> bool:
        """
        Close session, stop task container, and return actor to pool.

        Args:
            session_id: Session identifier

        Returns:
            True if session was closed, False if not found
        """
        session = self._sessions.pop(session_id, None)
        if not session:
            return False

        # Close the actor's external session
        try:
            await session.env_actor_handle.close_external.remote()
        except Exception as e:
            logger.warning(f"Error closing session {session_id}: {e}")

        # Stop task container if not in pre-started mode
        if not PRE_STARTED_CONTAINER_MODE and session.task_container:
            await self._stop_task_container(session.task_container)

        # Return actor to pool for reuse (validated + capped)
        await self._return_actor(session.env_actor_handle)

        logger.info(f"Closed session {session_id}")
        return True

    async def _return_actor(self, actor: "ray.actor.ActorHandle") -> None:
        """Return actor to pool if healthy and pool not full."""
        if len(self._idle_actors) >= self._max_idle_actors:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
            return

        try:
            from w8_rl.rollout.env_actor import EnvState
            state = await actor.get_state.remote()
            if state == EnvState.DEGRADED or str(state) == EnvState.DEGRADED.value:
                ray.kill(actor, no_restart=True)
                return
        except Exception:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
            return

        self._idle_actors.append(actor)

    def get_stats(self) -> Dict[str, Any]:
        """Get manager statistics."""
        return {
            "active_sessions": len(self._sessions),
            "idle_actors": len(self._idle_actors),
            "session_ttl_s": self.session_ttl_s,
        }

    async def _get_or_create_actor(self) -> "ray.actor.ActorHandle":
        """Get an idle actor or create a new one."""
        while self._idle_actors:
            actor = self._idle_actors.pop()
            try:
                from w8_rl.rollout.env_actor import EnvState
                state = await actor.get_state.remote()
                if state == EnvState.DEGRADED or str(state) == EnvState.DEGRADED.value:
                    ray.kill(actor, no_restart=True)
                    continue
                return actor
            except Exception:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception:
                    pass
                continue

        # Create new EnvActor
        from w8_rl.rollout.env_actor import EnvActor

        env_id = self._next_env_id
        self._next_env_id += 1

        actor = EnvActor.remote(
            env_id=env_id,
            config=self.config,
        )

        # Boot the actor
        await actor.boot.remote()

        logger.info(f"Created new EnvActor {env_id}")
        return actor

    async def _start_task_container(
        self,
        task_id: str
    ) -> Tuple[str, int, Optional[Any]]:
        """
        Start task container via TaskExecutor.

        Per CODEX-RAY-SERVE.md: External-policy paths must start the task
        container before reset_external.

        Args:
            task_id: Task identifier

        Returns:
            Tuple of (serve_url, serve_port, container)
        """
        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        # Run blocking Docker operations in thread pool
        def _start_container():
            from w8_rl.tasks.executor import TaskExecutor

            executor = TaskExecutor(network=self._docker_network)
            spec = executor.load_task(task_id)

            # Build image if needed
            if not executor.image_exists(spec):
                logger.info(f"Building image for {task_id}...")
                executor.build_image(spec)

            # Start container
            container = executor.start_container(spec)
            import time
            import socket

            serve_port = spec.serve_port or 3000

            def _resolve_ip() -> str:
                container.reload()
                networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
                ip_addr = networks.get(self._docker_network, {}).get("IPAddress", "")
                if not ip_addr:
                    for net in networks.values():
                        ip_addr = net.get("IPAddress")
                        if ip_addr:
                            break
                if not ip_addr:
                    container_name = f"task-{task_id.replace('/', '-').replace('__', '-').lower()}"
                    ip_addr = container_name
                return ip_addr

            def _port_open(host: str, port: int) -> bool:
                try:
                    with socket.create_connection((host, port), timeout=1):
                        return True
                except OSError:
                    return False

            deadline = time.monotonic() + self._task_start_timeout_s
            ip = ""
            while time.monotonic() < deadline:
                ip = _resolve_ip()
                if ip and _port_open(ip, serve_port):
                    break
                time.sleep(self._task_start_poll_s)

            if not ip or not _port_open(ip, serve_port):
                raise RuntimeError(
                    f"Task container {task_id} did not become ready on port {serve_port}"
                )

            serve_url = f"http://{ip}:{serve_port}"
            logger.info(f"Task container started: {serve_url}")
            return serve_url, serve_port, container

        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor() as pool:
            return await loop.run_in_executor(pool, _start_container)

    async def _stop_task_container(self, container: Any) -> None:
        """Stop and remove task container."""
        if not container:
            return

        import asyncio
        from concurrent.futures import ThreadPoolExecutor

        def _stop():
            try:
                container.stop(timeout=10)
                container.remove(force=True)
                logger.info("Stopped task container")
            except Exception as e:
                logger.warning(f"Error stopping container: {e}")

        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor() as pool:
            await loop.run_in_executor(pool, _stop)

    async def _cleanup_loop(self) -> None:
        """Background task to cleanup expired sessions."""
        while self._running:
            try:
                await asyncio.sleep(CLEANUP_INTERVAL_S)
                await self._cleanup_expired()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Cleanup loop error: {e}")

    async def _cleanup_expired(self) -> None:
        """Clean up expired sessions."""
        expired = [
            sid for sid, session in self._sessions.items()
            if session.is_expired(self.session_ttl_s)
        ]

        for session_id in expired:
            logger.info(f"Cleaning up expired session {session_id}")
            await self.close_session(session_id)

        if expired:
            logger.info(f"Cleaned up {len(expired)} expired sessions")


@ray.remote(num_cpus=0.1, max_concurrency=100)
class SessionManager(SessionManagerBase):
    """
    Ray Actor wrapper for SessionManagerBase.

    Provides distributed access to session management.
    """

    pass
