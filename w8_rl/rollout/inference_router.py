"""
Inference router for the rollout system.

Per-node Ray Actor that:
- Collects observations from EnvActors
- Batches with WebGym-style timing (max_wait_ms OR max_batch_size)
- Calls PolicyBackend for inference
- Dispatches actions back to EnvActors

Ray Configuration:
- num_cpus=1: Full CPU for inference coordination
- Must be colocated with EnvActors via placement group for screenshot locality

Uses asyncio.to_thread(ray.wait) pattern to avoid blocking.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import ray

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.flow_control import FairScheduler, BatchCollector
from w8_rl.rollout.messages import ActionReady, ActionSpec, ActionType, ObsReady
from w8_rl.rollout.policy_backend import PolicyBackend

logger = logging.getLogger(__name__)


class RouterState(Enum):
    """InferenceRouter state machine states."""

    IDLE = "IDLE"
    COLLECTING = "COLLECTING"
    INFERRING = "INFERRING"
    DISPATCHING = "DISPATCHING"
    STOPPED = "STOPPED"


@dataclass
class RouterMetrics:
    """Metrics for InferenceRouter."""

    total_batches: int = 0
    total_observations: int = 0
    total_actions_dispatched: int = 0
    backend_timeouts: int = 0
    noop_fallbacks: int = 0

    # Latency tracking
    time_to_action_ms: List[int] = field(default_factory=list)
    batch_latency_ms: List[int] = field(default_factory=list)

    def record_batch(self, batch_size: int, latency_ms: int) -> None:
        """Record batch processing."""
        self.total_batches += 1
        self.total_observations += batch_size
        self.batch_latency_ms.append(latency_ms)
        if len(self.batch_latency_ms) > 1000:
            self.batch_latency_ms = self.batch_latency_ms[-1000:]

    def record_action_dispatch(self, time_to_action_ms: int) -> None:
        """Record action dispatch."""
        self.total_actions_dispatched += 1
        self.time_to_action_ms.append(time_to_action_ms)
        if len(self.time_to_action_ms) > 1000:
            self.time_to_action_ms = self.time_to_action_ms[-1000:]

    def get_p50_time_to_action(self) -> int:
        """Get P50 time to action in ms."""
        if not self.time_to_action_ms:
            return 0
        sorted_times = sorted(self.time_to_action_ms)
        return sorted_times[len(sorted_times) // 2]

    def get_p95_time_to_action(self) -> int:
        """Get P95 time to action in ms."""
        if not self.time_to_action_ms:
            return 0
        sorted_times = sorted(self.time_to_action_ms)
        idx = int(len(sorted_times) * 0.95)
        return sorted_times[min(idx, len(sorted_times) - 1)]


class InferenceRouterBase:
    """
    Base class for inference router that routes observations to inference and actions back to envs.

    This base class contains all the implementation logic and can be
    instantiated directly for testing without Ray.

    LOCALITY CONSTRAINT (in Ray mode):
    This actor reads screenshot files from local filesystem. It MUST be
    colocated with EnvActors via Ray placement group to ensure file access.

    State machine:
    - IDLE: Waiting for observations
    - COLLECTING: Assembling batch (waiting for max_batch_size or max_wait_ms)
    - INFERRING: Backend inference in progress
    - DISPATCHING: Sending actions to EnvActors
    - STOPPED: Router is stopped

    Key patterns:
    - Fire-and-forget submit_observation(): Returns immediately, may drop internally
    - WebGym-style batching: max_wait_ms OR max_batch_size (no stragglers)
    - asyncio.to_thread(ray.wait): Avoid blocking on Ray ObjectRefs
    - NOOP fallback: Return NOOP on backend timeout
    """

    def __init__(
        self,
        backend: Any,  # PolicyBackend or ActorHandle to PolicyBackendActor
        config: RolloutConfig,
    ):
        """
        Initialize InferenceRouter.

        Args:
            backend: PolicyBackend for inference (or ActorHandle in Ray mode)
            config: RolloutConfig with timing parameters
        """
        self.backend = backend
        self.config = config
        # Check if backend is a Ray actor handle
        self._backend_is_actor = hasattr(backend, '_actor_id')

        # Flow control
        self.scheduler = FairScheduler(per_env_size=config.per_env_queue_size)
        self.collector = BatchCollector(
            scheduler=self.scheduler,
            max_batch_size=config.max_batch_size,
            max_wait_ms=config.max_wait_ms,
        )

        # EnvActor Ray handles (replaces callbacks)
        self._env_actor_handles: Dict[int, "ray.actor.ActorHandle"] = {}

        # Legacy callbacks (for non-Ray usage)
        self._env_dispatchers: Dict[int, Callable[[ActionReady], None]] = {}

        # Observation timestamps for time_to_action calculation
        self._obs_timestamps: Dict[tuple, float] = {}  # (env_id, epoch, step_id) -> time

        # State
        self.state = RouterState.IDLE
        self.metrics = RouterMetrics()

        # Background loop task
        self._loop_task: Optional[asyncio.Task] = None
        self._running = False

    def register_actor(self, env_id: int, actor_handle: "ray.actor.ActorHandle") -> None:
        """
        Register an EnvActor via its Ray handle.

        Args:
            env_id: Environment ID
            actor_handle: Ray actor handle for the EnvActor
        """
        self.scheduler.register_env(env_id)
        self._env_actor_handles[env_id] = actor_handle
        logger.debug(f"Router registered env {env_id} (Ray actor), total handles: {len(self._env_actor_handles)}")

    def register_env(self, env_id: int, dispatcher: Callable[[ActionReady], None]) -> None:
        """
        Register an environment with its action dispatcher (legacy callback).

        Args:
            env_id: Environment ID
            dispatcher: Callable to dispatch ActionReady to env
        """
        self.scheduler.register_env(env_id)
        self._env_dispatchers[env_id] = dispatcher
        logger.debug(f"Router registered env {env_id} (callback)")

    def unregister_env(self, env_id: int) -> None:
        """
        Unregister an environment.

        Args:
            env_id: Environment ID
        """
        self.scheduler.unregister_env(env_id)
        self._env_actor_handles.pop(env_id, None)
        self._env_dispatchers.pop(env_id, None)
        logger.debug(f"Router unregistered env {env_id}")

    def submit_observation(self, obs: ObsReady) -> None:
        """
        Submit observation from EnvActor. Fire-and-forget.

        This is the Ray-compatible method name called by EnvActor.
        Returns immediately. Observation may be dropped if queue is full.

        Args:
            obs: ObsReady to submit
        """
        logger.debug(f"Router received obs from env {obs.env_id}, epoch={obs.episode_epoch}, step={obs.step_id}")

        # Record timestamp for time_to_action calculation
        key = (obs.env_id, obs.episode_epoch, obs.step_id)
        self._obs_timestamps[key] = time.monotonic()

        # Fire-and-forget: don't care about return value
        accepted = self.scheduler.submit(obs)
        logger.debug(f"Router obs accepted={accepted}, pending={self.scheduler.pending_count()}")
        if not accepted:
            # Clean up timestamp if dropped
            self._obs_timestamps.pop(key, None)

    def submit_obs(self, obs: ObsReady) -> None:
        """Alias for submit_observation (legacy name)."""
        self.submit_observation(obs)

    def start(self) -> None:
        """Start the router's background batch loop."""
        if self._running:
            return

        self._running = True
        self._loop_task = asyncio.create_task(self._batch_loop())
        logger.info("InferenceRouter started")

    def stop(self) -> None:
        """Stop the router's background batch loop."""
        self._running = False
        self.state = RouterState.STOPPED

        if self._loop_task:
            self._loop_task.cancel()
            self._loop_task = None

        logger.info("InferenceRouter stopped")

    async def _batch_loop(self) -> None:
        """
        Main batch processing loop.

        Continuously:
        1. Collect batch (COLLECTING)
        2. Call backend (INFERRING)
        3. Dispatch actions (DISPATCHING)
        4. Repeat
        """
        while self._running:
            try:
                # Transition: IDLE -> COLLECTING
                self.state = RouterState.COLLECTING

                # Collect batch with WebGym-style timing
                batch = await self.collector.collect_batch()

                if not batch:
                    self.state = RouterState.IDLE
                    continue

                # Transition: COLLECTING -> INFERRING
                self.state = RouterState.INFERRING
                batch_start = time.monotonic()

                # Call backend with timeout
                actions = await self._infer_with_timeout(batch)

                batch_latency_ms = int((time.monotonic() - batch_start) * 1000)
                self.metrics.record_batch(len(batch), batch_latency_ms)

                # Transition: INFERRING -> DISPATCHING
                self.state = RouterState.DISPATCHING

                # Dispatch actions to envs
                for action in actions:
                    self._dispatch_action(action)

                # Transition: DISPATCHING -> IDLE
                self.state = RouterState.IDLE

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Router batch loop error: {e}")
                self.state = RouterState.IDLE
                await asyncio.sleep(0.1)  # Brief backoff on error

    def _load_screenshot_bytes(self, batch: List[ObsReady]) -> List[ObsReady]:
        """
        Load screenshot bytes for each observation in batch.

        Used for remote backends (IMPALA/SEED-RL style) where the backend
        runs on a different node and cannot access local screenshot files.

        Args:
            batch: List of ObsReady to enhance with screenshot bytes

        Returns:
            Same batch with obs_ref.screenshot_bytes populated
        """
        from pathlib import Path

        for obs in batch:
            if obs.obs_ref.screenshot_bytes is None:
                path = Path(obs.obs_ref.screenshot_path)
                if path.exists():
                    obs.obs_ref.screenshot_bytes = path.read_bytes()
                else:
                    logger.warning(f"Screenshot not found: {path}")
        return batch

    async def _infer_with_timeout(self, batch: List[ObsReady]) -> List[ActionReady]:
        """
        Call backend with timeout. Return NOOP on timeout.

        Handles both:
        - Plain PolicyBackend: await self.backend.infer(batch) (local file access)
        - ActorHandle: Load bytes locally, then ray.get(self.backend.infer.remote(batch))

        Args:
            batch: List of ObsReady to infer

        Returns:
            List of ActionReady (NOOP on timeout)
        """
        try:
            # Call backend with timeout
            if self._backend_is_actor:
                # Ray actor handle - load screenshot bytes locally before sending
                # This enables multi-node without shared filesystem (IMPALA/SEED-RL style)
                batch = self._load_screenshot_bytes(batch)

                # Use ray.wait with timeout instead of asyncio.wait_for + ray.get
                # This properly cancels the task on timeout instead of leaving
                # orphaned ray.get calls that accumulate and exhaust threadpool
                def call_with_ray_timeout():
                    obj_ref = self.backend.infer.remote(batch)
                    ready, not_ready = ray.wait(
                        [obj_ref], timeout=self.config.backend_timeout_s
                    )
                    if ready:
                        return ray.get(ready[0])
                    else:
                        # Cancel the Ray task to free resources
                        try:
                            ray.cancel(obj_ref, force=True)
                        except Exception:
                            pass  # Best effort cancellation
                        raise asyncio.TimeoutError("Backend inference timed out")

                actions = await asyncio.to_thread(call_with_ray_timeout)
            else:
                # Plain PolicyBackend - direct async call (reads files locally)
                actions = await asyncio.wait_for(
                    self.backend.infer(batch),
                    timeout=self.config.backend_timeout_s,
                )
            return actions

        except asyncio.TimeoutError:
            self.metrics.backend_timeouts += 1
            logger.warning(
                f"Backend timeout after {self.config.backend_timeout_s}s "
                f"for batch of {len(batch)}"
            )

            # Return NOOP for all items
            self.metrics.noop_fallbacks += len(batch)
            return [
                ActionReady(
                    env_id=obs.env_id,
                    episode_epoch=obs.episode_epoch,
                    step_id=obs.step_id,
                    action=ActionSpec(type=ActionType.NOOP),
                )
                for obs in batch
            ]

    def _dispatch_action(self, action: ActionReady) -> None:
        """
        Dispatch action to the correct env via Ray or callback.

        Args:
            action: ActionReady to dispatch
        """
        env_id = action.env_id
        logger.debug(f"Router dispatching action to env {env_id}")

        # Calculate time_to_action
        key = (action.env_id, action.episode_epoch, action.step_id)
        obs_time = self._obs_timestamps.pop(key, None)

        if obs_time is not None:
            time_to_action_ms = int((time.monotonic() - obs_time) * 1000)
            self.metrics.record_action_dispatch(time_to_action_ms)

        # Try Ray actor handle first
        actor_handle = self._env_actor_handles.get(env_id)
        if actor_handle is not None:
            try:
                # Fire-and-forget Ray remote call
                actor_handle.receive_action.remote(action)
                logger.debug(f"Router dispatched action to env {env_id} via Ray")
                return
            except Exception as e:
                logger.error(f"Error dispatching action via Ray to env {env_id}: {e}")
                return

        # Fall back to legacy callback
        dispatcher = self._env_dispatchers.get(env_id)
        if dispatcher is not None:
            try:
                dispatcher(action)
            except Exception as e:
                logger.error(f"Error dispatching action via callback to env {env_id}: {e}")
            return

        logger.warning(f"No dispatcher for env {env_id}")

    def get_state(self) -> RouterState:
        """Get current router state."""
        return self.state

    def get_stats(self) -> dict:
        """Get router statistics."""
        return {
            "state": self.state.value,
            "registered_envs": len(self._env_dispatchers) + len(self._env_actor_handles),
            "registered_actor_handles": len(self._env_actor_handles),
            "registered_callbacks": len(self._env_dispatchers),
            "pending_obs": self.scheduler.pending_count(),
            "total_batches": self.metrics.total_batches,
            "total_observations": self.metrics.total_observations,
            "total_actions_dispatched": self.metrics.total_actions_dispatched,
            "backend_timeouts": self.metrics.backend_timeouts,
            "noop_fallbacks": self.metrics.noop_fallbacks,
            "time_to_action_p50_ms": self.metrics.get_p50_time_to_action(),
            "time_to_action_p95_ms": self.metrics.get_p95_time_to_action(),
            "scheduler_stats": self.scheduler.get_stats(),
        }


@ray.remote(num_cpus=1)
class InferenceRouter(InferenceRouterBase):
    """
    Ray Actor wrapper for InferenceRouterBase.

    Ray Configuration:
    - num_cpus=1: Full CPU for inference coordination
    - Must be colocated with EnvActors via placement group

    Use InferenceRouterBase directly for testing without Ray.
    """
    pass


# Ray-compatible version for actual deployment
def create_ray_inference_router(backend_ref, config: RolloutConfig, node_id: str):
    """
    Create InferenceRouter as Ray actor with node affinity.

    This is a factory function that returns a Ray actor reference.
    In production, use this to ensure router is colocated with EnvActors.

    Note: This requires Ray to be imported and initialized.

    Args:
        backend_ref: Ray ObjectRef to PolicyBackend actor
        config: RolloutConfig
        node_id: Node ID for placement

    Returns:
        Ray actor handle for InferenceRouter
    """
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    @ray.remote
    class RayInferenceRouter:
        """Ray actor wrapper for InferenceRouter."""

        def __init__(self, backend_ref, config: RolloutConfig):
            # Get backend from ref
            self.backend = ray.get(backend_ref)
            self.router = InferenceRouter(self.backend, config)

        def register_env(self, env_id: int, actor_handle):
            """Register env with actor handle for dispatch."""

            def dispatcher(action: ActionReady):
                # Fire-and-forget remote call
                actor_handle.receive_action.remote(action)

            self.router.register_env(env_id, dispatcher)

        def submit_obs(self, obs: ObsReady) -> None:
            """Submit observation (fire-and-forget)."""
            self.router.submit_obs(obs)

        def start(self):
            """Start router loop."""
            self.router.start()

        def stop(self):
            """Stop router loop."""
            self.router.stop()

        def get_stats(self) -> dict:
            """Get router stats."""
            return self.router.get_stats()

    # Create with node affinity
    return RayInferenceRouter.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=node_id,
            soft=False,  # Hard placement requirement
        ),
    ).remote(backend_ref, config)
