"""
Environment master for task allocation.

Ray Actor (singleton) that:
- Allocates tasks to EnvActors with no episode barriers
- Tracks node health and quarantines flapping nodes
- Manages placement groups for EnvActor + InferenceRouter colocation

Implements immediate task dispatch (no episode barriers) per ROLLOUT.md v8.
"""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, TYPE_CHECKING

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.messages import EnvError, StartEpisode
from w8_rl.rollout.schedulers import FifoScheduler, TaskScheduler
from w8_rl.rollout.horizon import HorizonPolicy, FixedHorizonPolicy, BucketedHorizonPolicy

if TYPE_CHECKING:
    from ray.util.placement_group import PlacementGroup

logger = logging.getLogger(__name__)


class MasterState(Enum):
    """EnvMaster states."""
    RUNNING = "RUNNING"
    DRAINING = "DRAINING"
    STOPPED = "STOPPED"


@dataclass
class NodeHealth:
    """Health tracking for a node."""
    error_count: int = 0
    last_error_time: float = 0.0
    error_window_s: float = 300.0  # 5 minutes
    flap_threshold: int = 10

    def record_error(self, reason: str) -> None:
        """Record an error."""
        now = time.monotonic()
        # Reset if outside window
        if now - self.last_error_time > self.error_window_s:
            self.error_count = 0
        self.error_count += 1
        self.last_error_time = now

    @property
    def is_flapping(self) -> bool:
        """Check if node is flapping."""
        return self.error_count >= self.flap_threshold


@dataclass
class MasterMetrics:
    """Metrics for EnvMaster."""
    tasks_dispatched: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    nodes_quarantined: int = 0


class EnvMasterBase:
    """
    Base class for environment master task allocation.

    This base class contains all the implementation logic and can be
    instantiated directly for testing without Ray.

    Key behaviors:
    - Immediate slot reassignment on worker_ready()
    - No "wait for all envs" barrier
    - GRPO-aware scheduling (same task -> K envs)
    - Node health tracking and quarantine
    - Placement group management for actor colocation
    """

    def __init__(self, config: RolloutConfig):
        """
        Initialize EnvMaster.

        Args:
            config: RolloutConfig with GRPO and scheduling parameters
        """
        self.config = config
        self.grpo_k = config.grpo_k
        self.flap_threshold = 10  # Errors before node quarantine

        # Initialize scheduler based on config
        if config.scheduler_type == "shds":
            from w8_rl.rollout.schedulers.shds import ShdsScheduler
            self.scheduler: TaskScheduler = ShdsScheduler(
                mix={
                    "easy": config.shds_easy_ratio,
                    "medium": config.shds_medium_ratio,
                    "hard": config.shds_hard_ratio,
                },
                seed=config.shds_seed,
            )
        else:
            self.scheduler: TaskScheduler = FifoScheduler()

        # Initialize horizon policy based on config
        if config.horizon_policy == "bucketed":
            self.horizon_policy: HorizonPolicy = BucketedHorizonPolicy(
                bucket_horizons={
                    "easy": config.bucket_horizons_easy,
                    "medium": config.bucket_horizons_medium,
                    "hard": config.bucket_horizons_hard,
                    "unknown": config.bucket_horizons_medium,
                }
            )
        else:
            self.horizon_policy: HorizonPolicy = FixedHorizonPolicy(config.max_steps)

        # Task payloads (kept separate from scheduler for dispatch)
        self.task_payloads: Dict[str, Dict[str, Any]] = {}

        # Episode counter for max_episodes limit (needed for SHDS)
        self.episodes_completed: int = 0

        # Worker tracking
        self.idle_workers: Set[int] = set()
        self.busy_workers: Dict[int, str] = {}  # env_id -> task_id

        # EnvActor Ray handles (replaces callbacks)
        self._env_actor_handles: Dict[int, "ray.actor.ActorHandle"] = {}

        # Legacy callbacks (for non-Ray usage)
        self._env_dispatchers: Dict[int, Callable[[StartEpisode], None]] = {}

        # Node health
        self.node_health: Dict[str, NodeHealth] = {}
        self.quarantined_nodes: Set[str] = set()
        self.env_to_node: Dict[int, str] = {}

        # Placement groups (node_id -> PlacementGroup)
        self.placement_groups: Dict[str, "PlacementGroup"] = {}

        # Actor handles per placement group
        self._node_routers: Dict[str, "ray.actor.ActorHandle"] = {}
        self._node_actors: Dict[str, List["ray.actor.ActorHandle"]] = {}

        # GRPO scheduling
        self._grpo_pending: Dict[str, int] = {}  # task_id -> remaining slots

        # Counter for env_id assignment
        self._next_env_id_counter: int = 0

        # Counter for node index (for human-readable naming)
        self._next_node_index: int = 0

        # State
        self.state = MasterState.RUNNING
        self.metrics = MasterMetrics()

    def _next_env_id(self) -> int:
        """Get next env_id."""
        env_id = self._next_env_id_counter
        self._next_env_id_counter += 1
        return env_id

    def load_tasks(self, task_ids: List[str], payloads: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        """
        Load tasks into the scheduler.

        Args:
            task_ids: List of task IDs
            payloads: Optional map of task_id -> payload
        """
        # Load into scheduler
        self.scheduler.load_tasks(task_ids, payloads)

        # Keep local copy of payloads for dispatch
        if payloads:
            self.task_payloads.update(payloads)

        logger.info(f"Loaded {len(task_ids)} tasks into scheduler")

    async def create_node_placement_group(self, node_id: str) -> "PlacementGroup":
        """
        Create placement group for a worker node.

        Ensures EnvActors and InferenceRouter are colocated for screenshot locality.
        Uses node resource keys to pin bundles to the specific node.

        Args:
            node_id: Unique node identifier

        Returns:
            PlacementGroup for the node
        """
        # Bundle layout: N EnvActors (0.5 CPU each) + 1 InferenceRouter (1 CPU)
        # Include node resource key to pin bundles to this specific node
        workers_per_node = self.config.workers_per_node
        node_res = f"node:{node_id}"

        # Each bundle requires a tiny amount of the node-specific resource to ensure
        # bundles are placed on the correct node (not just colocated anywhere)
        bundles = [
            {"CPU": 0.5, node_res: 0.001} for _ in range(workers_per_node)
        ] + [
            {"CPU": 1, node_res: 0.001}
        ]

        pg = ray.util.placement_group(bundles, strategy="STRICT_PACK")
        await pg.ready()

        self.placement_groups[node_id] = pg
        logger.info(f"Created placement group for node {node_id} with {workers_per_node} actors + 1 router")
        return pg

    async def spawn_node_actors(
        self,
        node_id: str,
        pg: "PlacementGroup",
        backend: Any,  # PolicyBackend
    ) -> None:
        """
        Spawn EnvActors and InferenceRouter on a node's placement group.

        Args:
            node_id: Node identifier
            pg: PlacementGroup for the node
            backend: PolicyBackend for inference
        """
        from w8_rl.rollout.env_actor import EnvActor
        from w8_rl.rollout.inference_router import InferenceRouter

        workers_per_node = self.config.workers_per_node

        # Get node index for human-readable naming
        node_index = self._next_node_index
        self._next_node_index += 1

        # Spawn router in last bundle (colocated with actors)
        # Use NodeAffinitySchedulingStrategy with soft=False for hard affinity
        # This ensures actors FAIL if the target node is unavailable (rather than migrating)
        router = InferenceRouter.options(
            name=f"router_node{node_index}",
            placement_group=pg,
            placement_group_bundle_index=workers_per_node,  # Last bundle
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=node_id,
                soft=False,  # Hard constraint - fail if node unavailable
            ),
        ).remote(backend, self.config)

        self._node_routers[node_id] = router
        self._node_actors[node_id] = []

        # Start the router's background batch loop
        router.start.remote()

        # Get handles to self and trainer for actor callbacks
        # Use namespace from config to ensure we find the right actors
        namespace = self.config.ray_namespace
        try:
            master_handle = ray.get_actor("env_master", namespace=namespace)
        except Exception:
            # Fallback: use runtime context to get self handle
            master_handle = ray.get_runtime_context().current_actor
        trainer_handle = None
        try:
            trainer_handle = ray.get_actor("trainer", namespace=namespace)
        except Exception:
            pass

        # Spawn actors in remaining bundles
        for i in range(workers_per_node):
            env_id = self._next_env_id()

            # Compute per-env CDP/ADB URLs for multi-sidecar setups
            # Templates use: {node_index}, {slot}, {env_id}
            cdp_url = None
            adb_host = None
            if self.config.cdp_url_template:
                cdp_url = self.config.cdp_url_template.format(
                    node_index=node_index, slot=i, env_id=env_id
                )
            if self.config.adb_host_template:
                adb_host = self.config.adb_host_template.format(
                    node_index=node_index, slot=i, env_id=env_id
                )

            # Use NodeAffinitySchedulingStrategy with soft=False for hard affinity
            # This ensures actors FAIL if the target node is unavailable (rather than migrating)
            actor = EnvActor.options(
                name=f"env_{env_id}",
                placement_group=pg,
                placement_group_bundle_index=i,
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=False,  # Hard constraint - fail if node unavailable
                ),
            ).remote(
                env_id=env_id,
                config=self.config,
                router_handle=router,
                trainer_handle=trainer_handle,
                master_handle=master_handle,
                cdp_url=cdp_url,
                adb_host=adb_host,
            )

            # Register with router
            router.register_actor.remote(env_id, actor)

            # Boot the actor (BOOTING -> READY)
            # Don't wait for boot to complete - let it happen asynchronously
            # and worker_ready will be called when ready
            actor.boot.remote()

            # Track actor
            self._env_actor_handles[env_id] = actor
            self._node_actors[node_id].append(actor)
            self.env_to_node[env_id] = node_id
            # Don't mark as idle yet - boot() will complete and call worker_ready
            # self.idle_workers.add(env_id)

            logger.debug(f"Spawned EnvActor {env_id} on node {node_id}")

        logger.info(f"Spawned {workers_per_node} actors on node {node_id}")

    def register_actor(
        self,
        env_id: int,
        actor_handle: "ray.actor.ActorHandle",
        node_id: str = "",
    ) -> None:
        """Register an EnvActor via Ray handle."""
        self._env_actor_handles[env_id] = actor_handle
        self.env_to_node[env_id] = node_id
        self.idle_workers.add(env_id)
        logger.debug(f"Master registered env {env_id} on node {node_id} (Ray actor)")

    def register_env(
        self,
        env_id: int,
        dispatcher: Callable[[StartEpisode], None],
        node_id: str = "",
    ) -> None:
        """Register an environment (legacy callback)."""
        self._env_dispatchers[env_id] = dispatcher
        self.env_to_node[env_id] = node_id
        self.idle_workers.add(env_id)
        logger.debug(f"Master registered env {env_id} on node {node_id} (callback)")

    def unregister_env(self, env_id: int) -> None:
        """Unregister an environment."""
        self._env_actor_handles.pop(env_id, None)
        self._env_dispatchers.pop(env_id, None)
        self.idle_workers.discard(env_id)
        self.busy_workers.pop(env_id, None)
        self.env_to_node.pop(env_id, None)

    def report_error(self, error: EnvError) -> None:
        """
        Receive error report from EnvActor.

        Called by EnvActor._report_error() via Ray remote call.

        Args:
            error: Error report from EnvActor
        """
        self.worker_error(error)

    def worker_ready(
        self,
        env_id: int,
        previous_task_id: Optional[str] = None,
        outcome: Optional[str] = None,
        steps: Optional[int] = None,
        duration_s: Optional[float] = None,
    ) -> None:
        """
        Worker finished episode, immediately assign new task.

        No episode barrier - dispatches immediately if tasks available.

        Args:
            env_id: Environment ID
            previous_task_id: Task that was completed (if any)
            outcome: Outcome of previous task
            steps: Number of steps taken in the episode (for scheduler feedback)
            duration_s: Episode duration in seconds (for scheduler feedback)
        """
        # Track completion - map outcome reasons to success/failure
        # Success outcomes: "completed", "success", "finished"
        # Failure outcomes: everything else (timeout, error, aborted, etc.)
        if previous_task_id:
            self.episodes_completed += 1
            success_outcomes = {"completed", "success", "finished"}
            if outcome in success_outcomes:
                self.metrics.tasks_completed += 1
            else:
                self.metrics.tasks_failed += 1

            # Update scheduler with completion info
            if steps is not None and duration_s is not None:
                self.scheduler.on_task_complete(
                    previous_task_id, outcome or "unknown", steps, duration_s
                )
            else:
                # Backward compatibility: treat as error if no step info
                self.scheduler.on_task_error(previous_task_id, "no_step_info")

        # Remove from busy_workers (always - releases the slot)
        self.busy_workers.pop(env_id, None)

        # Move to idle (unless env is degraded - it's no longer usable)
        if outcome != "degraded":
            self.idle_workers.add(env_id)
            # Immediate dispatch if running and tasks available
            if self.state == MasterState.RUNNING:
                self._try_dispatch(env_id)
        else:
            # Degraded env - remove from idle_workers too (won't get new tasks)
            self.idle_workers.discard(env_id)
            logger.warning(f"Env {env_id} marked as degraded, removed from active pool")

    def worker_error(self, error: EnvError) -> None:
        """
        Track errors for node health.

        Args:
            error: Error report from EnvActor
        """
        node_id = error.node_id
        if not node_id:
            node_id = self.env_to_node.get(error.env_id, "unknown")

        # Get or create health tracker
        if node_id not in self.node_health:
            self.node_health[node_id] = NodeHealth(flap_threshold=self.flap_threshold)

        health = self.node_health[node_id]
        health.record_error(error.reason)

        logger.warning(
            f"Node {node_id} error: {error.reason} "
            f"(count: {health.error_count})"
        )

        # Check for quarantine
        if health.is_flapping and node_id not in self.quarantined_nodes:
            self._quarantine_node(node_id)

    def _try_dispatch(self, env_id: int) -> bool:
        """Try to dispatch a task to an env."""
        # Check if node is quarantined
        node_id = self.env_to_node.get(env_id, "")
        if node_id in self.quarantined_nodes:
            logger.debug(f"Env {env_id} on quarantined node {node_id}")
            return False

        # Check max_episodes limit (required for SHDS which samples forever)
        if self.config.max_episodes is not None:
            if self.episodes_completed >= self.config.max_episodes:
                logger.debug(f"max_episodes limit reached ({self.config.max_episodes})")
                return False

        # Get next task
        task_id = self._get_next_task(env_id)
        if not task_id:
            return False

        # Dispatch
        self._dispatch_task(env_id, task_id)
        return True

    def _get_next_task(self, env_id: int) -> Optional[str]:
        """Get next task from scheduler.

        GRPO handling stays in EnvMaster - scheduler decides which task,
        EnvMaster ensures K repetitions for GRPO.

        Args:
            env_id: Environment requesting a task (passed to scheduler for future affinity)
        """
        # First check GRPO pending (unchanged - this is EnvMaster's responsibility)
        for task_id, remaining in list(self._grpo_pending.items()):
            if remaining > 0:
                self._grpo_pending[task_id] = remaining - 1
                if self._grpo_pending[task_id] == 0:
                    del self._grpo_pending[task_id]
                return task_id

        # Use scheduler to get next task
        task_id = self.scheduler.next_task(env_id=env_id)
        if task_id:
            # Setup GRPO slots (K-1 more needed after this one)
            if self.grpo_k > 1:
                self._grpo_pending[task_id] = self.grpo_k - 1
            return task_id

        return None

    def _dispatch_task(self, env_id: int, task_id: str) -> None:
        """Dispatch task to env via Ray or callback (fire-and-forget)."""
        self.idle_workers.discard(env_id)
        self.busy_workers[env_id] = task_id

        payload = self.task_payloads.get(task_id, {}).copy()

        # Add max_steps from horizon policy
        payload["max_steps"] = self.horizon_policy.get_max_steps(
            task_id, self.scheduler.task_stats
        )

        start = StartEpisode(task_id=task_id, task_payload=payload)

        # Try Ray actor handle first
        actor_handle = self._env_actor_handles.get(env_id)
        if actor_handle is not None:
            try:
                actor_handle.start_episode.remote(task_id, payload)
                self.metrics.tasks_dispatched += 1
                logger.debug(f"Dispatched task {task_id} to env {env_id} (Ray)")
                return
            except Exception as e:
                logger.error(f"Error dispatching via Ray to env {env_id}: {e}")
                return

        # Fall back to legacy callback
        dispatcher = self._env_dispatchers.get(env_id)
        if dispatcher:
            dispatcher(start)
            self.metrics.tasks_dispatched += 1
            logger.debug(f"Dispatched task {task_id} to env {env_id} (callback)")

    def _quarantine_node(self, node_id: str) -> None:
        """Quarantine a flapping node."""
        self.quarantined_nodes.add(node_id)
        self.metrics.nodes_quarantined += 1
        logger.error(f"Node {node_id} quarantined due to flapping")

    def schedule_grpo_task(self, task_id: str, payload: Dict[str, Any] = None) -> None:
        """
        Schedule a task for GRPO (runs on K envs).

        Args:
            task_id: Task identifier
            payload: Task payload
        """
        if payload:
            self.task_payloads[task_id] = payload
        self._grpo_pending[task_id] = self.grpo_k

        # Try to dispatch to idle workers
        for env_id in list(self.idle_workers):
            if self._grpo_pending.get(task_id, 0) > 0:
                self._try_dispatch(env_id)

    def drain(self) -> None:
        """Stop accepting new tasks, wait for completion."""
        self.state = MasterState.DRAINING
        logger.info("EnvMaster draining")

    def stop(self) -> None:
        """Stop the master."""
        self.state = MasterState.STOPPED
        logger.info("EnvMaster stopped")

    def is_complete(self) -> bool:
        """Check if all tasks are complete.

        For FIFO: complete when scheduler queue is empty
        For SHDS: complete when max_episodes reached (since it samples forever)
        """
        # Check if max_episodes limit reached
        if self.config.max_episodes is not None:
            if self.episodes_completed >= self.config.max_episodes:
                # Wait for in-flight episodes to finish
                return not self._grpo_pending and not self.busy_workers

        # Check if scheduler is exhausted (FIFO: empty queue, SHDS: never)
        if self.scheduler.is_exhausted():
            return not self._grpo_pending and not self.busy_workers

        return False

    def get_stats(self) -> dict:
        """Get master statistics including scheduler metrics."""
        scheduler_stats = self.scheduler.get_stats()
        return {
            "state": self.state.value,
            "episodes_completed": self.episodes_completed,
            "max_episodes": self.config.max_episodes,
            "grpo_pending": sum(self._grpo_pending.values()),
            "idle_workers": len(self.idle_workers),
            "busy_workers": len(self.busy_workers),
            "quarantined_nodes": len(self.quarantined_nodes),
            "tasks_dispatched": self.metrics.tasks_dispatched,
            "tasks_completed": self.metrics.tasks_completed,
            "tasks_failed": self.metrics.tasks_failed,
            # Scheduler config
            "scheduler_type": self.config.scheduler_type,
            "horizon_policy": self.config.horizon_policy,
            "scheduler_exhausted": self.scheduler.is_exhausted(),
            # Scheduler stats
            **{f"scheduler_{k}": v for k, v in scheduler_stats.items()},
        }


@ray.remote(num_cpus=1)
class EnvMaster(EnvMasterBase):
    """
    Ray Actor wrapper for EnvMasterBase.

    Ray Configuration:
    - num_cpus=1: Full CPU for scheduling
    - Singleton: Use named actor with lifetime="detached"

    Use EnvMasterBase directly for testing without Ray.
    """
    pass
