"""
RolloutCoordinator - Entry point for the distributed rollout system.

Ray Cluster Management:
- Initializes Ray runtime
- Creates singleton actors (EnvMaster, TrainerActor)
- Manages placement groups for actor colocation
- Coordinates system lifecycle

This is NOT a Ray actor - it runs on the head node and orchestrates
all other Ray actors.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import ray

from swe_rl.rollout.config import RolloutConfig
from swe_rl.rollout.env_actor import EnvActor, EnvState
from swe_rl.rollout.env_master import EnvMaster, MasterState
from swe_rl.rollout.inference_router import InferenceRouter
from swe_rl.rollout.policy_backend import create_backend, PolicyBackend, PolicyBackendActor
from swe_rl.rollout.trainer_actor import TrainerActor

logger = logging.getLogger(__name__)


@dataclass
class NodeInfo:
    """Information about a compute node."""
    node_id: str
    hostname: str = ""
    resources: Dict[str, float] = field(default_factory=dict)


@dataclass
class CoordinatorMetrics:
    """Metrics for RolloutCoordinator."""
    total_envs: int = 0
    total_nodes: int = 0
    tasks_started: int = 0
    tasks_completed: int = 0


class RolloutCoordinator:
    """
    Entry point for the distributed rollout system.

    NOT a Ray actor - runs on head node and orchestrates all Ray actors.

    Responsibilities:
    - Ray runtime initialization
    - Singleton actor creation (EnvMaster, TrainerActor)
    - Placement group management for actor colocation
    - Per-node backend placement (GPU locality for LocalVLM)
    - Lifecycle management (start, stop, drain)

    Architecture:
    - EnvMaster: Singleton, task scheduling
    - TrainerActor: Singleton, trajectory collection
    - Per-node: InferenceRouter + EnvActors (colocated via placement group)
    """

    def __init__(self, config: RolloutConfig):
        """
        Initialize RolloutCoordinator.

        Args:
            config: Rollout configuration
        """
        self.config = config

        # Ray actor handles
        self._master_handle: Optional["ray.actor.ActorHandle"] = None
        self._trainer_handle: Optional["ray.actor.ActorHandle"] = None

        # Legacy local references (for non-Ray testing)
        self.env_actors: Dict[int, EnvActor] = {}
        self.routers: Dict[str, InferenceRouter] = {}  # node_id -> router
        self.backends: Dict[str, Any] = {}  # node_id -> backend (PolicyBackend or ActorHandle)

        # Node to env mapping
        self.node_to_envs: Dict[str, List[int]] = {}

        # Legacy local references (for non-Ray testing)
        self.master: Optional[EnvMaster] = None
        self.trainer: Optional[TrainerActor] = None

        # Node discovery
        self.nodes: List[NodeInfo] = []

        # Metrics
        self.metrics = CoordinatorMetrics()

        # State
        self._started = False
        self._ray_initialized = False

    def _init_ray(self) -> None:
        """
        Initialize Ray runtime.

        Connects to existing cluster or starts local Ray instance.
        """
        if self._ray_initialized:
            return

        try:
            # Try to connect to existing cluster
            address = self.config.ray_address
            if address:
                ray.init(
                    address=address,
                    namespace=self.config.ray_namespace,
                    dashboard_host=self.config.ray_dashboard_host,
                    ignore_reinit_error=True,
                )
            else:
                # Start local Ray if no cluster
                ray.init(
                    namespace=self.config.ray_namespace,
                    dashboard_host=self.config.ray_dashboard_host,
                    ignore_reinit_error=True,
                )

            self._ray_initialized = True
            logger.info(f"Ray initialized, dashboard at http://localhost:8265")
        except Exception as e:
            # If ray_address was explicitly set, fail hard - user intended Ray mode
            if self.config.ray_address:
                raise RuntimeError(
                    f"Ray initialization failed (ray_address={self.config.ray_address}): {e}. "
                    f"Cannot proceed - user explicitly requested Ray mode."
                ) from e
            # If no address set, local mode is acceptable (unit tests, local dev)
            logger.warning(f"Ray initialization failed: {e}, running in local mode")

    def discover_nodes(self) -> List[NodeInfo]:
        """
        Discover available compute nodes.

        In production with Ray, this uses ray.nodes().
        For testing or local mode, creates a single default node.

        Returns:
            List of NodeInfo objects
        """
        # If Ray is initialized, discover from cluster
        if self._ray_initialized and ray.is_initialized():
            try:
                ray_nodes = ray.nodes()
                self.nodes = []
                for node in ray_nodes:
                    if node.get("alive", False):
                        self.nodes.append(NodeInfo(
                            node_id=node.get("NodeID", "unknown"),
                            hostname=node.get("NodeName", "localhost"),
                            resources=node.get("Resources", {"CPU": 1}),
                        ))
                logger.info(f"Discovered {len(self.nodes)} Ray nodes")
                return self.nodes
            except Exception as e:
                logger.warning(f"Ray node discovery failed: {e}")

        # Fallback: create a default node for local testing
        if not self.nodes:
            self.nodes = [
                NodeInfo(
                    node_id="default-node",
                    hostname="localhost",
                    resources={"CPU": 4, "GPU": 0},
                )
            ]
        return self.nodes

    def set_nodes(self, nodes: List[NodeInfo]) -> None:
        """Set nodes manually (for testing)."""
        self.nodes = nodes

    def start(self, task_list: List[str], task_payloads: Optional[Dict[str, Dict]] = None) -> None:
        """
        Start the rollout system with Ray actors.

        Creates:
        1. EnvMaster (singleton) - task scheduling
        2. TrainerActor (singleton) - trajectory collection
        3. Per-node: PlacementGroup with InferenceRouter + EnvActors

        Args:
            task_list: List of task IDs to process
            task_payloads: Optional map of task_id -> payload (auto-loaded if not provided)
        """
        if self._started:
            logger.warning("RolloutCoordinator already started")
            return

        logger.info(f"Starting RolloutCoordinator with {len(task_list)} tasks")

        # Auto-load task payloads from task directories if not provided
        if task_payloads is None:
            task_payloads = self._load_task_payloads(task_list)
            logger.info(f"Auto-loaded payloads for {len(task_payloads)} tasks")

        # 1. Initialize Ray
        self._init_ray()

        # 2. Discover nodes
        nodes = self.discover_nodes()
        self.metrics.total_nodes = len(nodes)

        # Check if we're in Ray mode
        use_ray = self._ray_initialized and ray.is_initialized()

        if use_ray:
            self._start_ray_mode(task_list, task_payloads or {}, nodes)
        else:
            self._start_local_mode(task_list, task_payloads or {}, nodes)

        self._started = True
        self.metrics.tasks_started = len(task_list)
        logger.info(
            f"RolloutCoordinator started: "
            f"{self.metrics.total_envs} envs on {self.metrics.total_nodes} nodes "
            f"({'Ray' if use_ray else 'local'} mode)"
        )

    def _start_ray_mode(
        self,
        task_list: List[str],
        task_payloads: Dict[str, Dict],
        nodes: List[NodeInfo],
    ) -> None:
        """
        Start in Ray distributed mode.

        Creates named Ray actors with proper placement.
        """
        logger.info("Starting in Ray distributed mode")

        # Kill any existing actors from previous runs
        for actor_name in ["trainer", "env_master"]:
            try:
                existing = ray.get_actor(actor_name, namespace=self.config.ray_namespace)
                logger.info(f"Killing existing {actor_name} actor")
                ray.kill(existing)
            except ValueError:
                pass  # Actor doesn't exist

        # 1. Create singleton TrainerActor (on head node)
        self._trainer_handle = TrainerActor.options(
            name="trainer",
            lifetime="detached",
            namespace=self.config.ray_namespace,
        ).remote(self.config)
        logger.info("Created TrainerActor (singleton)")

        # 2. Create singleton EnvMaster (on head node)
        self._master_handle = EnvMaster.options(
            name="env_master",
            lifetime="detached",
            namespace=self.config.ray_namespace,
        ).remote(self.config)
        logger.info("Created EnvMaster (singleton)")

        # 3. Load tasks into master
        ray.get(self._master_handle.load_tasks.remote(task_list, task_payloads))

        # 4. Create backend actor(s)
        # - Gemini: Single shared actor (better rate limit coordination)
        # - LocalVLM: Per-node actors (GPU locality)
        shared_backend_handle = None
        if self.config.backend == "gemini":
            # Kill existing backend if present
            try:
                existing = ray.get_actor("policy_backend", namespace=self.config.ray_namespace)
                logger.info("Killing existing policy_backend actor")
                ray.kill(existing)
            except ValueError:
                pass

            # Create single shared backend (IMPALA/SEED-RL style)
            shared_backend_handle = PolicyBackendActor.options(
                name="policy_backend",
                namespace=self.config.ray_namespace,
                lifetime="detached",
            ).remote(self.config, "shared")
            self.backends["shared"] = shared_backend_handle
            logger.info("Created shared PolicyBackendActor 'policy_backend' for Gemini")

        # 5. Create per-node components via placement groups
        env_id = 0
        for node in nodes:
            node_id = node.node_id
            self.node_to_envs[node_id] = []

            # Get or create backend for this node
            if self.config.backend == "gemini":
                # Use shared backend for Gemini
                backend_handle = shared_backend_handle
            else:
                # Create per-node backend for LocalVLM (GPU locality)
                backend_name = f"backend_{node_id}"
                backend_handle = PolicyBackendActor.options(
                    name=backend_name,
                    namespace=self.config.ray_namespace,
                    lifetime="detached",
                ).remote(self.config, node_id)
                self.backends[node_id] = backend_handle
                logger.info(f"Created PolicyBackendActor '{backend_name}' for node {node_id}")

            # Create placement group and spawn actors
            pg_future = self._master_handle.create_node_placement_group.remote(node_id)
            pg = ray.get(pg_future)

            # Spawn router and actors on this placement group
            ray.get(self._master_handle.spawn_node_actors.remote(
                node_id, pg, backend_handle
            ))

            # Track env IDs (calculated based on workers_per_node)
            for _ in range(self.config.workers_per_node):
                self.node_to_envs[node_id].append(env_id)
                env_id += 1

            logger.debug(f"Spawned actors on node {node_id}")

        self.metrics.total_envs = env_id

        # 5. Start routers
        # Get router handles from master and start them
        for node_id in self.node_to_envs.keys():
            try:
                # Routers are started automatically when spawned
                pass
            except Exception as e:
                logger.warning(f"Error starting router for node {node_id}: {e}")

        # Note: Workers will call worker_ready themselves after boot() completes
        # This ensures tasks are only dispatched to actors that are actually ready

    def _start_local_mode(
        self,
        task_list: List[str],
        task_payloads: Dict[str, Dict],
        nodes: List[NodeInfo],
    ) -> None:
        """
        Start in local mode (no Ray, for testing).

        Creates local Python objects directly.
        """
        logger.info("Starting in local mode (no Ray)")

        # Create per-node components
        env_id = 0
        for node in nodes:
            node_id = node.node_id
            self.node_to_envs[node_id] = []

            # Create backend (per-node for LocalVLM)
            backend = create_backend(self.config, node_id)
            self.backends[node_id] = backend

            # Create router (per-node) - use class directly, not Ray actor
            router = InferenceRouter.__ray_actor_class__(backend, self.config)
            self.routers[node_id] = router

            # Create EnvActors (per-node) - use class directly
            # Note: In local mode, we use callbacks instead of Ray handles
            # The callbacks are set after master/trainer are created
            actors_to_boot = []
            for _ in range(self.config.workers_per_node):
                actor = EnvActor.__ray_actor_class__(
                    env_id=env_id,
                    config=self.config,
                    # No Ray handles in local mode - use callbacks instead
                )
                self.env_actors[env_id] = actor
                actors_to_boot.append(actor)

                # Register with router for receiving actions
                router.register_env(env_id, actor.receive_action)

                # Track node mapping
                self.node_to_envs[node_id].append(env_id)

                env_id += 1

            # Boot actors in local mode (Ray mode boots via remote calls)
            # Use asyncio.run() to handle event loop creation - asyncio.create_task()
            # requires a running event loop which doesn't exist in sync context
            import asyncio
            if actors_to_boot:
                async def boot_all():
                    await asyncio.gather(*[actor.boot() for actor in actors_to_boot])
                asyncio.run(boot_all())

            logger.debug(
                f"Created {self.config.workers_per_node} envs on node {node_id}"
            )

        self.metrics.total_envs = env_id

        # Create EnvMaster - use class directly
        self.master = EnvMaster.__ray_actor_class__(self.config)
        self.master.load_tasks(task_list, task_payloads)

        # Register envs with master
        for node_id, env_ids in self.node_to_envs.items():
            for eid in env_ids:
                actor = self.env_actors[eid]

                def make_dispatcher(actor_ref):
                    def dispatch(start_episode):
                        # Use asyncio.run() to handle event loop creation
                        # asyncio.create_task() requires a running event loop
                        import asyncio
                        asyncio.run(
                            actor_ref.start_episode(
                                start_episode.task_id,
                                start_episode.task_payload
                            )
                        )
                    return dispatch

                self.master.register_env(eid, make_dispatcher(actor), node_id)

        # Create TrainerActor - use class directly
        self.trainer = TrainerActor.__ray_actor_class__(self.config)

        # Wire legacy callbacks for local mode
        # These replace Ray handles for obs/trajectory/error/worker_ready submission
        for node_id, env_ids in self.node_to_envs.items():
            router = self.routers[node_id]
            for eid in env_ids:
                actor = self.env_actors[eid]

                # Observation submission -> Router
                def make_obs_submitter(router_ref):
                    def submit(obs_ready):
                        router_ref.submit_observation(obs_ready)
                    return submit
                actor._obs_submitter = make_obs_submitter(router)

                # Trajectory submission -> Trainer
                def make_traj_submitter(trainer_ref):
                    def submit(chunk):
                        trainer_ref.receive_trajectory(chunk)
                    return submit
                actor._trajectory_submitter = make_traj_submitter(self.trainer)

                # Error reporting -> Master
                def make_error_reporter(master_ref):
                    def report(error):
                        master_ref.worker_error(error)
                    return report
                actor._error_reporter = make_error_reporter(self.master)

                # Worker ready notification -> Master
                # Create a mock handle-like object for _master_handle
                # Ray handles have attributes like handle.method that have .remote()
                # So we need: handle.worker_ready.remote(...) and handle.report_error.remote(...)
                class MockMethod:
                    """Mimics a Ray actor method stub with .remote()."""
                    def __init__(self, target_func):
                        self._target_func = target_func

                    def remote(self, *args, **kwargs):
                        """Call the target function synchronously (local mode)."""
                        return self._target_func(*args, **kwargs)

                class LocalMasterHandle:
                    """Mimics a Ray actor handle for local mode."""
                    def __init__(self, master):
                        # These must be attributes with .remote(), not methods
                        self.worker_ready = MockMethod(master.worker_ready)
                        self.report_error = MockMethod(master.worker_error)

                # Set a local handle that mimics Ray handle behavior
                actor._master_handle = LocalMasterHandle(self.master)

        # Start routers
        for router in self.routers.values():
            router.start()

        # Signal workers ready (triggers initial dispatch)
        for env_id in self.env_actors:
            self.master.worker_ready(env_id)

    def stop(self) -> None:
        """Stop the rollout system."""
        if not self._started:
            return

        logger.info("Stopping RolloutCoordinator")

        use_ray = self._ray_initialized and ray.is_initialized()

        if use_ray:
            # Kill Ray actors
            try:
                if self._master_handle:
                    ray.kill(self._master_handle)
                    logger.debug("Killed EnvMaster actor")
            except Exception as e:
                logger.warning(f"Error killing EnvMaster: {e}")

            try:
                if self._trainer_handle:
                    ray.kill(self._trainer_handle)
                    logger.debug("Killed TrainerActor")
            except Exception as e:
                logger.warning(f"Error killing TrainerActor: {e}")

            # Kill backend actors
            for node_id, backend_handle in self.backends.items():
                try:
                    if hasattr(backend_handle, '_actor_id'):
                        ray.kill(backend_handle)
                        logger.debug(f"Killed backend actor for node {node_id}")
                except Exception as e:
                    logger.warning(f"Error killing backend for node {node_id}: {e}")

            # Optionally shutdown Ray
            # ray.shutdown()  # Don't shutdown - leave cluster running
        else:
            # Stop local routers
            for router in self.routers.values():
                router.stop()

            # Stop local master
            if self.master:
                self.master.stop()

        self._started = False
        logger.info("RolloutCoordinator stopped")

    def drain(self) -> None:
        """Drain the system (finish current tasks, no new dispatch)."""
        if self.master:
            self.master.drain()

    def is_complete(self) -> bool:
        """Check if all tasks are complete."""
        if self.master:
            return self.master.is_complete()
        return False

    def get_env_actor(self, env_id: int) -> Optional[EnvActor]:
        """Get EnvActor by ID."""
        return self.env_actors.get(env_id)

    def get_router(self, node_id: str) -> Optional[InferenceRouter]:
        """Get InferenceRouter for a node."""
        return self.routers.get(node_id)

    def get_node_for_env(self, env_id: int) -> Optional[str]:
        """Get node ID for an env."""
        for node_id, env_ids in self.node_to_envs.items():
            if env_id in env_ids:
                return node_id
        return None

    def get_stats(self) -> Dict[str, Any]:
        """Get coordinator statistics."""
        stats = {
            "total_envs": self.metrics.total_envs,
            "total_nodes": self.metrics.total_nodes,
            "tasks_started": self.metrics.tasks_started,
            "started": self._started,
        }

        use_ray = self._ray_initialized and ray.is_initialized()

        if use_ray:
            # Ray mode: get stats from actor handles
            if self._master_handle:
                try:
                    stats["master"] = ray.get(self._master_handle.get_stats.remote())
                except Exception as e:
                    stats["master"] = {"error": str(e)}

            if self._trainer_handle:
                try:
                    stats["trainer"] = ray.get(self._trainer_handle.get_stats.remote())
                except Exception as e:
                    stats["trainer"] = {"error": str(e)}

            # Get router and env stats from master
            # In Ray mode, the master spawns and tracks all actors
            if self._master_handle:
                try:
                    master_stats = stats.get("master", {})
                    # Router stats are included in the spawn
                    router_handles = master_stats.get("_node_routers", {})
                    # For now, get all stats from what master knows
                    stats["routers"] = {}
                    stats["envs"] = {}
                except Exception as e:
                    pass

        else:
            # Local mode: use local references
            if self.master:
                stats["master"] = self.master.get_stats()

            if self.trainer:
                stats["trainer"] = self.trainer.get_stats()

            router_stats = {}
            for node_id, router in self.routers.items():
                router_stats[node_id] = router.get_stats()
            stats["routers"] = router_stats

            env_stats = {}
            for env_id, actor in self.env_actors.items():
                env_stats[env_id] = actor.get_stats()
            stats["envs"] = env_stats

            # Aggregate metrics
            total_steps = sum(
                actor.metrics.total_steps
                for actor in self.env_actors.values()
            )
            stats["total_steps"] = total_steps

            if self.trainer:
                stats["trajectories_collected"] = self.trainer.metrics.trajectories_received

        return stats

    def get_env_stats(self, env_id: int) -> Optional[Dict[str, Any]]:
        """Get stats for a specific env."""
        actor = self.env_actors.get(env_id)
        if actor:
            return actor.get_stats()
        return None

    def inject_action_delay(self, env_id: int, delay_s: float) -> bool:
        """
        Inject action delay for testing.

        Args:
            env_id: Environment ID
            delay_s: Delay in seconds

        Returns:
            True if successful
        """
        actor = self.env_actors.get(env_id)
        if actor and hasattr(actor, 'inject_action_delay'):
            actor.inject_action_delay(delay_s)
            return True
        return False

    def inject_cdp_disconnect(self, env_id: int) -> bool:
        """
        Inject CDP disconnect for testing.

        Args:
            env_id: Environment ID

        Returns:
            True if successful
        """
        actor = self.env_actors.get(env_id)
        if actor and hasattr(actor, 'inject_cdp_disconnect'):
            actor.inject_cdp_disconnect()
            return True
        return False

    def _load_task_payloads(self, task_list: List[str]) -> Dict[str, Dict]:
        """
        Load task payloads from existing task directories.

        Reads metadata.json from each task directory to extract
        serve_url, serve_cmd, and other task-specific config.

        Args:
            task_list: List of task IDs

        Returns:
            Dict mapping task_id -> payload dict
        """
        payloads: Dict[str, Dict] = {}
        tasks_dir = Path("tasks")

        for task_id in task_list:
            # Check for canary tasks first (no underscore convention)
            if task_id.startswith("canary_"):
                task_dir = tasks_dir / task_id
            else:
                task_dir = tasks_dir / task_id

            metadata_path = task_dir / "metadata.json"
            if metadata_path.exists():
                try:
                    with open(metadata_path) as f:
                        metadata = json.load(f)

                    payloads[task_id] = {
                        "serve_url": metadata.get("visual_test_url"),
                        "serve_cmd": metadata.get("serve_cmd"),
                        "serve_port": metadata.get("serve_port", 8000),
                        "test_cmd": metadata.get("test_cmd"),
                        "problem_statement": metadata.get("problem_statement"),
                        "patch": metadata.get("patch"),
                    }
                    logger.debug(f"Loaded payload for task {task_id}")
                except Exception as e:
                    logger.warning(f"Failed to load metadata for {task_id}: {e}")
                    payloads[task_id] = {}
            else:
                logger.warning(f"No metadata.json for task {task_id}")
                payloads[task_id] = {}

        return payloads

    def _get_container_serve_url(self, task_id: str) -> str:
        """
        Get the serve URL for a task container.

        Assumes the container is running on the Docker network
        with the task_id as part of its hostname.

        Args:
            task_id: Task identifier

        Returns:
            HTTP URL to the task's dev server
        """
        # Convert task_id format (django__django-10914 → django-django-10914)
        container_name = task_id.replace("__", "-")
        return f"http://{container_name}:8000"
