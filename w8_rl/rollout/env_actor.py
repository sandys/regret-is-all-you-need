"""
Environment actor for the rollout system.

Implements the 8-state EnvWorker from ROLLOUT.md v8:
- BOOTING: Initial startup
- READY: Waiting for task assignment
- RESETTING: Userspace reboot and CDP reconnect
- OBSERVING: Capturing screenshot and emitting observation
- WAITING_ACTION: Waiting for action from InferenceRouter
- ACTING: Executing action
- TERMINATING: Episode cleanup
- DEGRADED: Error state (CDP disconnect threshold exceeded)

Key correctness guarantees:
- receive_action() ALWAYS validates (epoch, step_id)
- AT-MOST-ONCE action delivery per step
- CDP disconnect transitions to DEGRADED after threshold

Ray Actor:
- Decorated with @ray.remote for distributed execution
- Uses placement groups to colocate with InferenceRouter
- Auto-restart on failures (max_restarts=3)
"""

import asyncio
import base64
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

import imagehash
import ray
from PIL import Image
from ray.util.metrics import Counter, Gauge

from w8_rl.browser.cdp_client import CDPClient, CDPConnectionError
from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.early_stop import DefaultStopPolicy, DomProgressStopPolicy, EarlyStopPolicy
from w8_rl.rollout.env_reset import reset_environment as userspace_reset_environment
from w8_rl.rollout.messages import (
    ActionReady,
    ActionSpec,
    ActionType,
    EnvError,
    ObsReady,
    ObsRef,
    TrajectoryChunk,
    Transition,
)
from w8_rl.rollout.operation_queues import (
    Operation,
    OperationDispatcher,
    OperationType,
    QueueConfig,
)

logger = logging.getLogger(__name__)


class EnvState(Enum):
    """EnvActor state machine states (8 states from v8 spec)."""

    BOOTING = "BOOTING"
    READY = "READY"
    RESETTING = "RESETTING"
    OBSERVING = "OBSERVING"
    WAITING_ACTION = "WAITING_ACTION"
    ACTING = "ACTING"
    TERMINATING = "TERMINATING"
    DEGRADED = "DEGRADED"


@dataclass
class EnvMetrics:
    """Metrics for EnvActor."""

    total_steps: int = 0
    total_episodes: int = 0
    stale_actions: int = 0
    out_of_order_actions: int = 0
    duplicate_actions: int = 0
    cdp_disconnects: int = 0
    action_timeouts: int = 0
    early_terminations: int = 0
    stuck_loop_terminations: int = 0  # Action repetition detection

    # Timing
    step_times_ms: list[int] = field(default_factory=list)

    def record_step(self, step_time_ms: int) -> None:
        """Record step completion."""
        self.total_steps += 1
        self.step_times_ms.append(step_time_ms)
        if len(self.step_times_ms) > 1000:
            self.step_times_ms = self.step_times_ms[-1000:]

    def get_avg_step_time_ms(self) -> float:
        """Get average step time in ms."""
        if not self.step_times_ms:
            return 0.0
        return sum(self.step_times_ms) / len(self.step_times_ms)


class CDPDisconnectError(Exception):
    """Raised when CDP connection is lost."""

    pass


class EarlyTerminationSignal(Exception):
    """Raised when early termination is detected."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


class EnvActorBase:
    """
    Base class for environment actor with 8-state machine.

    This base class contains all the implementation logic and can be
    instantiated directly for testing without Ray.

    Manages a single environment instance:
    - Connects to emulator/browser via CDP
    - Captures screenshots for observations
    - Executes actions
    - Collects trajectory data

    Placement (in Ray mode):
    - Must be colocated with InferenceRouter via placement group
    - This ensures screenshot locality (files readable by router)

    State machine ensures correct action ordering and fault recovery.
    """

    def __init__(
        self,
        env_id: int,
        config: RolloutConfig,
        router_handle: Optional["ray.actor.ActorHandle"] = None,
        trainer_handle: Optional["ray.actor.ActorHandle"] = None,
        master_handle: Optional["ray.actor.ActorHandle"] = None,
        cdp_url: str | None = None,
        adb_host: str | None = None,
        cdp_pool_handle: Optional["ray.actor.ActorHandle"] = None,
        clip_server_handle: Optional["ray.actor.ActorHandle"] = None,
    ):
        """
        Initialize EnvActor.

        Args:
            env_id: Unique environment ID
            config: RolloutConfig
            router_handle: Ray handle to InferenceRouter (for observations)
            trainer_handle: Ray handle to TrainerActor (for trajectories)
            master_handle: Ray handle to EnvMaster (for errors)
            cdp_url: Per-env CDP URL (overrides config.cdp_url if provided)
            adb_host: Per-env ADB host (overrides config.adb_host if provided)
            cdp_pool_handle: Optional Ray handle to shared CDPPool for BrowserContext isolation
            clip_server_handle: Optional Ray handle to shared CLIPServer for similarity computation
        """
        self.env_id = env_id
        self.config = config

        # Per-env CDP/ADB URLs (allow override from EnvMaster for multi-sidecar setups)
        self._cdp_url = cdp_url or config.cdp_url
        self._adb_host = adb_host or config.adb_host

        # Ray actor handles (replaces callbacks)
        self._router_handle = router_handle
        self._trainer_handle = trainer_handle
        self._master_handle = master_handle

        # Shared resource handles for parallel rollouts (Phase 1-2 of BrowserContext integration)
        # When cdp_pool_handle is provided, use BrowserContext isolation instead of own CDPClient
        self._cdp_pool_handle = cdp_pool_handle
        self._clip_server_handle = clip_server_handle

        # Context info when using CDPPool (populated by _acquire_pool_context)
        self._pool_context_info: dict[str, str] | None = None

        # State machine
        self.state = EnvState.BOOTING
        self.epoch = 0
        self.step_id = 0

        # Action handling (external actions from InferenceRouter)
        # Created lazily in boot() when event loop is running
        self.action_queue: asyncio.Queue | None = None
        self.action_received_for_step = False

        # Operation dispatcher for internal CDP operations (prevents GPU starvation)
        # Per ROLLOUT.md v8: separate queues for navigate, screenshot, execute, eval
        self._op_dispatcher = OperationDispatcher(QueueConfig(
            navigate_max_size=config.navigate_queue_size,
            screenshot_max_size=config.screenshot_queue_size,
            execute_max_size=config.execute_queue_size,
            eval_max_size=config.eval_queue_size,
        ))

        # Current task
        self.current_task_id: str | None = None
        self.current_task_payload: dict[str, Any] = {}

        # External mode flag - when True, the async episode loop won't interfere
        # with reset_external/step_external calls (prevents action_timeout from
        # clearing current_task_payload)
        self._using_external_mode: bool = False

        # Horizon enforcement (max_steps from payload or config default)
        self.max_steps: int = config.max_steps

        # Early stop policy (configurable)
        if config.early_stop_policy == "dom_progress":
            self._early_stop: EarlyStopPolicy = DomProgressStopPolicy(
                patience=config.dom_patience
            )
        else:
            self._early_stop: EarlyStopPolicy = DefaultStopPolicy()

        # Trajectory buffer
        self.transitions: list[Transition] = []
        self.episode_start_time: float | None = None

        # Current observation reference (for recording transitions with pre-action obs)
        self._current_obs_ref: ObsRef | None = None

        # Fault tracking
        self.cdp_disconnect_count = 0

        # Node info
        self.node_id = ""

        # Metrics
        self.metrics = EnvMetrics()

        # Ray metrics for dashboard visibility (initialized in boot())
        self._cdp_connected_gauge: Gauge | None = None
        self._cdp_disconnect_counter: Counter | None = None

        # Episode loop task
        self._loop_task: asyncio.Task | None = None
        self._running = False

        # Permanent degradation flag (prevents reuse)
        self._permanently_degraded = False

        # CDP client (initialized in _connect_cdp)
        self._cdp: CDPClient | None = None

        # Per-worker tab isolation (for cdp_isolation="per_worker_tabs")
        # When multiple EnvActors share a browser, each creates its own tab
        self._target_id: str | None = None
        self._session_id: str | None = None

        # Action repetition detection (perceptual hash based)
        # Detects when agent is stuck in a loop producing identical screenshots
        self._previous_screenshot_hash: imagehash.ImageHash | None = None
        self._repetition_count: int = 0
        self._max_repetitions: int = config.max_repetitions  # From config

    def get_env_id(self) -> int:
        """Get environment ID."""
        return self.env_id

    def get_state(self) -> EnvState:
        """Get current state."""
        return self.state

    def get_node_id(self) -> str:
        """Get node ID (for Ray placement verification)."""
        return self.node_id

    async def boot(self) -> bool:
        """
        Boot sequence: BOOTING -> READY.

        Returns:
            True if boot succeeded
        """
        self.state = EnvState.BOOTING
        logger.info(f"Env {self.env_id} booting")

        try:
            # Create action queue now (event loop is running)
            self.action_queue = asyncio.Queue()

            # Initialize Ray metrics for dashboard visibility
            self._cdp_connected_gauge = Gauge(
                "w8rl_cdp_connected",
                description="CDP connection status (1=connected, 0=disconnected)",
                tag_keys=("env_id", "node_id"),
            )
            self._cdp_disconnect_counter = Counter(
                "w8rl_cdp_disconnects",
                description="Total CDP disconnections",
                tag_keys=("env_id", "node_id"),
            )
            # Set default tags immediately to avoid missing-tag errors during _connect_cdp
            default_tags = {"env_id": str(self.env_id), "node_id": "unknown"}
            self._cdp_connected_gauge.set_default_tags(default_tags)
            self._cdp_disconnect_counter.set_default_tags(default_tags)

            # In real implementation, this would:
            # - Connect to emulator
            # - Launch browser
            # - Establish CDP connection
            # SKIP_CDP=1 allows SWE-bench training without browser
            skip_cdp = os.environ.get("SKIP_CDP", "").lower() in ("1", "true", "yes")
            if skip_cdp:
                logger.info(f"Env {self.env_id} skipping CDP (SKIP_CDP=1)")
                self._cdp = None
            else:
                await self._connect_cdp()

            # Start operation dispatcher for concurrent CDP operations
            self._op_dispatcher.start(self._execute_dispatched_operation)

            self.state = EnvState.READY
            logger.info(f"Env {self.env_id} ready")

            # Start the episode loop BEFORE notifying master
            # This ensures we're ready to process tasks when master sends them
            self.start()

            # Set node_id for placement verification (Issue 2E fix)
            if ray.is_initialized():
                try:
                    self.node_id = ray.get_runtime_context().get_node_id()
                except Exception:
                    pass  # node_id remains ""

            # Set default tags for Ray metrics now that we have node_id
            tags = {"env_id": str(self.env_id), "node_id": self.node_id or "unknown"}
            if self._cdp_connected_gauge:
                self._cdp_connected_gauge.set_default_tags(tags)
            if self._cdp_disconnect_counter:
                self._cdp_disconnect_counter.set_default_tags(tags)

            # Notify master that we're ready for tasks (Ray mode required)
            if self._master_handle is not None:
                self._master_handle.worker_ready.remote(self.env_id)
                logger.debug(f"Env {self.env_id} notified master of readiness")

            return True

        except Exception as e:
            logger.error(f"Env {self.env_id} boot failed: {e}")
            self._mark_permanently_degraded("boot_failed", str(e))
            return False

    async def start_episode(
        self,
        task_id: str,
        task_payload: dict[str, Any],
    ) -> None:
        """
        Start new episode: READY -> RESETTING -> OBSERVING.

        Args:
            task_id: Task identifier
            task_payload: Task configuration
        """
        if self._permanently_degraded:
            raise RuntimeError(
                f"Env {self.env_id} permanently degraded - create new actor"
            )

        if self.state != EnvState.READY:
            logger.warning(
                f"Env {self.env_id} start_episode called in state {self.state}"
            )

        # Increment epoch for new episode
        self.epoch += 1
        self.step_id = 0
        self.action_received_for_step = False
        self.transitions = []
        self.current_task_id = task_id
        self.current_task_payload = task_payload
        self.episode_start_time = time.monotonic()
        self.metrics.total_episodes += 1

        # Extract max_steps from payload (set by EnvMaster via horizon policy)
        self.max_steps = int(task_payload.get("max_steps", self.config.max_steps))

        # Reset early stop policy for new episode
        self._early_stop.reset()

        # Reset repetition tracking for new episode
        self._previous_screenshot_hash = None
        self._repetition_count = 0

        logger.info(
            f"Env {self.env_id} starting episode {self.epoch} for task {task_id}"
        )

        # Transition: READY -> RESETTING
        self.state = EnvState.RESETTING

        try:
            await self._reset_environment()
            await self._load_task(task_payload)

            # Transition: RESETTING -> OBSERVING
            self.state = EnvState.OBSERVING
            await self._produce_observation()

        except CDPDisconnectError:
            await self._handle_cdp_disconnect()
        except EarlyTerminationSignal as e:
            # Shouldn't happen on first observation (no previous hash), but handle it
            if e.reason == "stuck_loop":
                self.metrics.stuck_loop_terminations += 1
            await self._terminate("early_termination", e.reason)
        except Exception as e:
            logger.error(f"Env {self.env_id} episode start failed: {e}")
            await self._terminate("error", str(e))

    def receive_action(self, action: ActionReady) -> None:
        """
        Receive action from InferenceRouter.

        ALWAYS validates (epoch, step_id) before accepting.
        Implements AT-MOST-ONCE delivery per step.

        Args:
            action: ActionReady from InferenceRouter
        """
        logger.debug(
            f"Env {self.env_id} receive_action: action.epoch={action.episode_epoch}, "
            f"my_epoch={self.epoch}, action.step={action.step_id}, my_step={self.step_id}, state={self.state}"
        )

        # Guard 1: Epoch mismatch (stale action from previous episode)
        if action.episode_epoch != self.epoch:
            self.metrics.stale_actions += 1
            logger.debug(
                f"Env {self.env_id} dropping stale action: "
                f"epoch {action.episode_epoch} != {self.epoch}"
            )
            return

        # Guard 2: Step ID mismatch (out-of-order action)
        if action.step_id != self.step_id:
            self.metrics.out_of_order_actions += 1
            logger.debug(
                f"Env {self.env_id} dropping out-of-order action: "
                f"step {action.step_id} != {self.step_id}"
            )
            return

        # Guard 3: Already received action for this step (duplicate)
        if self.action_received_for_step:
            self.metrics.duplicate_actions += 1
            logger.debug(
                f"Env {self.env_id} dropping duplicate action for step {self.step_id}"
            )
            return

        # Accept action (AT-MOST-ONCE)
        self.action_received_for_step = True
        self.action_queue.put_nowait(action)
        logger.debug(
            f"Env {self.env_id} accepted action for step {self.step_id}, "
            f"queue size={self.action_queue.qsize()}"
        )

    async def _episode_loop(self) -> None:
        """
        Main episode loop: Waits for tasks, processes actions.

        State flow:
        - READY: Waiting for task assignment (idle, stay in loop)
        - OBSERVING/WAITING_ACTION/ACTING: Processing episode
        - TERMINATING: Episode cleanup (exit after cleanup)
        - DEGRADED: Fatal error (exit permanently)

        The loop stays alive in READY to receive new tasks via start_episode().
        """
        while self._running and self.state != EnvState.DEGRADED:
            try:
                if self.state == EnvState.WAITING_ACTION:
                    # Wait for action with timeout
                    try:
                        action = await asyncio.wait_for(
                            self.action_queue.get(),
                            timeout=self.config.action_timeout_s,
                        )
                        await self._execute_action(action)
                    except asyncio.TimeoutError:
                        # In external mode, the async loop should NOT interfere
                        # External path (reset_external/step_external) handles its own timeouts
                        if self._using_external_mode:
                            continue
                        self.metrics.action_timeouts += 1
                        logger.warning(
                            f"Env {self.env_id} action timeout at step {self.step_id}"
                        )
                        await self._terminate("action_timeout")
                else:
                    # Small wait to prevent busy-loop
                    await asyncio.sleep(0.01)

            except CDPDisconnectError:
                await self._handle_cdp_disconnect()
            except EarlyTerminationSignal as e:
                # Track stuck_loop terminations separately
                if e.reason == "stuck_loop":
                    self.metrics.stuck_loop_terminations += 1
                await self._terminate("early_termination", e.reason)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Env {self.env_id} episode loop error: {e}")
                await self._terminate("error", str(e))

    async def _produce_observation(self) -> None:
        """
        Capture observation and submit to InferenceRouter.

        Transition: OBSERVING -> WAITING_ACTION

        Uses Ray actor handle to send observation to router (non-blocking).
        Falls back to callback for non-Ray usage.
        """
        step_start = time.monotonic()

        # Capture screenshot
        obs_ref = await self._capture_obs()

        # Save for transition recording (Issue 2C fix: use pre-action observation)
        self._current_obs_ref = obs_ref

        # Create ObsReady message
        obs_ready = ObsReady(
            env_id=self.env_id,
            episode_epoch=self.epoch,
            step_id=self.step_id,
            obs_ref=obs_ref,
            task_id=self.current_task_id,
        )

        # Submit observation via Ray (non-blocking)
        if self._router_handle is not None:
            # Ray remote call - fire and forget
            logger.debug(f"Env {self.env_id} submitting obs to router, step={self.step_id}")
            self._router_handle.submit_observation.remote(obs_ready)

        # Reset action flag for new step
        self.action_received_for_step = False

        # Transition: OBSERVING -> WAITING_ACTION
        self.state = EnvState.WAITING_ACTION
        logger.debug(f"Env {self.env_id} waiting for action at step {self.step_id}")

    async def _execute_action(self, action: ActionReady) -> None:
        """
        Execute action.

        Transition: WAITING_ACTION -> ACTING -> OBSERVING
        """
        step_start = time.monotonic()
        self.state = EnvState.ACTING

        try:
            # Apply injected delay (for fault injection testing)
            injected_delay = getattr(self, '_injected_action_delay_s', 0.0)
            if injected_delay > 0:
                logger.debug(f"Env {self.env_id} applying injected delay: {injected_delay}s")
                await asyncio.sleep(injected_delay)

            # Execute action via CDP
            result = await self._apply_action(action.action)

            # Check for terminal action
            if action.action.type in (ActionType.FINISH, ActionType.ABORT):
                await self._terminate(
                    "completed" if action.action.type == ActionType.FINISH else "aborted"
                )
                return

            # Check early termination signals (legacy method)
            if self._should_terminate(result):
                self.metrics.early_terminations += 1
                raise EarlyTerminationSignal("early_fail_detected")

            # Check early stop policy (new SPEC-ROLLOUT method)
            signals = result.get("signals", {})
            if self._early_stop.should_stop(signals, self.step_id, self.max_steps):
                self.metrics.early_terminations += 1
                raise EarlyTerminationSignal("early_stop_policy")

            # Record transition
            self._record_transition(action, result)

            # Success: increment step
            step_time_ms = int((time.monotonic() - step_start) * 1000)
            self.metrics.record_step(step_time_ms)
            self.step_id += 1

            # Check horizon enforcement (terminate if reached max_steps)
            if self.step_id >= self.max_steps:
                logger.info(
                    f"Env {self.env_id} reached max_steps={self.max_steps}, terminating"
                )
                await self._terminate("max_steps", f"reached {self.max_steps} steps")
                return

            # Transition: ACTING -> OBSERVING
            self.state = EnvState.OBSERVING
            await self._produce_observation()

        except CDPDisconnectError:
            raise
        except EarlyTerminationSignal:
            raise
        except Exception as e:
            logger.error(f"Env {self.env_id} action execution failed: {e}")
            await self._terminate("execution_error", str(e))

    async def _handle_cdp_disconnect(self) -> None:
        """
        Handle CDP disconnect.

        If below threshold: userspace reboot and retry.
        If at/above threshold: transition to DEGRADED.
        """
        self.cdp_disconnect_count += 1
        self.metrics.cdp_disconnects += 1
        logger.warning(
            f"Env {self.env_id} CDP disconnect #{self.cdp_disconnect_count}"
        )

        # Update Ray metrics
        if self._cdp_disconnect_counter:
            self._cdp_disconnect_counter.inc()
        if self._cdp_connected_gauge:
            self._cdp_connected_gauge.set(0)

        self._report_error("cdp_disconnect", f"count={self.cdp_disconnect_count}")

        if self.cdp_disconnect_count >= self.config.cdp_disconnect_threshold:
            logger.error(
                f"Env {self.env_id} CDP disconnect threshold exceeded, entering DEGRADED"
            )
            self._mark_permanently_degraded("degraded", "cdp_disconnect_threshold")
            await self._terminate("degraded")
            return

        # Try recovery: userspace reboot
        try:
            await self._reset_environment()
            # Update metric after successful recovery
            if self._cdp_connected_gauge:
                self._cdp_connected_gauge.set(1)
            self.state = EnvState.OBSERVING
            await self._produce_observation()
        except Exception as e:
            logger.error(f"Env {self.env_id} recovery failed: {e}")
            self._mark_permanently_degraded("recovery_failed", str(e))
            await self._terminate("recovery_failed", str(e))

    async def _terminate(
        self,
        reason: str,
        details: str = "",
    ) -> None:
        """
        Terminate episode: Any -> TERMINATING -> READY.

        Sends trajectory to TrainerActor via Ray, falls back to callback.

        Args:
            reason: Termination reason
            details: Additional details
        """
        prev_state = self.state
        self.state = EnvState.TERMINATING
        logger.info(
            f"Env {self.env_id} terminating episode {self.epoch}: {reason} ({details})"
        )

        # Calculate total reward
        total_reward = sum(t.reward for t in self.transitions)

        # Emit trajectory chunk
        if self.transitions:
            chunk = TrajectoryChunk(
                env_id=self.env_id,
                task_id=self.current_task_id or "",
                epoch=self.epoch,
                transitions=[t.to_dict() for t in self.transitions],
                is_terminal=True,
                total_reward=total_reward,
            )

            # Submit via Ray (non-blocking)
            if self._trainer_handle is not None:
                self._trainer_handle.receive_trajectory.remote(chunk)

        # Save task_id and episode metrics before clearing (needed for worker_ready notification)
        completed_task_id = self.current_task_id
        completed_steps = self.step_id
        completed_duration_s = 0.0
        if self.episode_start_time is not None:
            completed_duration_s = time.monotonic() - self.episode_start_time

        # Clear episode state
        self.transitions = []
        self.current_task_id = None
        self.current_task_payload = {}

        # Notify master about task completion (always, even when DEGRADED)
        # This releases the busy slot so is_complete() doesn't get stuck
        if self._master_handle is not None:
            # Use outcome "degraded" for DEGRADED envs so master knows not to
            # add this env to idle_workers
            actual_outcome = "degraded" if prev_state == EnvState.DEGRADED else reason
            self._master_handle.worker_ready.remote(
                self.env_id,
                previous_task_id=completed_task_id,
                outcome=actual_outcome,
                steps=completed_steps,
                duration_s=completed_duration_s,
            )
            logger.debug(
                f"Env {self.env_id} notified master of task completion "
                f"(outcome={actual_outcome}, steps={completed_steps}, duration={completed_duration_s:.2f}s)"
            )

        # Transition: TERMINATING -> READY (if not permanently DEGRADED)
        if prev_state != EnvState.DEGRADED and not self._permanently_degraded:
            self.state = EnvState.READY
        else:
            self.state = EnvState.DEGRADED

    def _record_transition(
        self,
        action: ActionReady,
        result: dict[str, Any],
        pre_action_obs: ObsRef | None = None,
    ) -> None:
        """
        Record transition in trajectory buffer.

        Issue 2C fix: Uses PRE-action observation (the observation that generated
        this action), not the POST-action observation from result.

        Args:
            action: The action that was taken
            result: Result from applying the action (contains reward, signals)
            pre_action_obs: Optional explicit pre-action observation (for testing)
        """
        # Use pre-action observation (Issue 2C fix)
        # Priority: explicit param > saved obs > fallback to result (legacy)
        if pre_action_obs is not None:
            obs_ref = pre_action_obs
        elif self._current_obs_ref is not None:
            obs_ref = self._current_obs_ref
        else:
            # Fallback: build from result (legacy behavior, shouldn't happen)
            logger.warning(f"Env {self.env_id} using POST-action obs in transition (no pre-action obs available)")
            obs_ref = ObsRef(
                env_id=self.env_id,
                episode_epoch=self.epoch,
                step_id=self.step_id,
                screenshot_path=result.get("screenshot_path", ""),
                url=result.get("url", ""),
                signals=result.get("signals", {}),
            )

        # Build next observation reference from result (POST-action state)
        next_obs_ref = ObsRef(
            env_id=self.env_id,
            episode_epoch=self.epoch,
            step_id=self.step_id + 1,  # Next step
            screenshot_path=result.get("screenshot_path", ""),
            url=result.get("url", ""),
            signals=result.get("signals", {}),
        )

        # Use Transition.next_obs_ref field (not info dict) for proper schema
        transition = Transition(
            step_id=self.step_id,
            obs_ref=obs_ref,
            action=action.action,
            reward=result.get("reward", 0.0),
            next_obs_ref=next_obs_ref,
            info=result.get("info", {}),
        )

        self.transitions.append(transition)

    def _should_terminate(self, result: dict[str, Any]) -> bool:
        """Check if early termination should occur."""
        # Check for failure signals
        signals = result.get("signals", {})
        if signals.get("task_failed"):
            return True
        if signals.get("max_steps_exceeded"):
            return True
        return False

    def _is_design2code_task(self) -> bool:
        task_type = self.current_task_payload.get("task_type")
        task_id = self.current_task_id or ""
        return task_type == "design2code" or task_id.startswith("design2code_")

    def _report_error(self, reason: str, details: str = "") -> None:
        """Report error to EnvMaster via Ray or callback."""
        error = EnvError(
            env_id=self.env_id,
            node_id=self.node_id,
            reason=reason,
            counters={
                "cdp_disconnects": self.metrics.cdp_disconnects,
                "action_timeouts": self.metrics.action_timeouts,
            },
        )

        # Submit via Ray (non-blocking)
        if self._master_handle is not None:
            self._master_handle.report_error.remote(error)

    def _mark_permanently_degraded(self, reason: str, details: str = "") -> None:
        """Mark this EnvActor as permanently degraded (not reusable)."""
        self._permanently_degraded = True
        self.state = EnvState.DEGRADED
        self._report_error(reason, details)

    # Real CDP implementations (replacing placeholders)

    async def _connect_cdp(self) -> None:
        """
        Connect to browser via CDP.

        When cdp_pool_handle is available, acquires a BrowserContext from the
        shared pool instead of creating a new CDPClient. This enables parallel
        rollouts without connection contention.
        """
        connect_start = time.monotonic()

        # Check if we should use CDPPool (Phase 1 of BrowserContext integration)
        if self._cdp_pool_handle is not None:
            await self._connect_via_pool()
            return

        # Legacy mode: create own CDPClient
        cdp_url = self._cdp_url
        logger.info(f"Env {self.env_id} connecting to CDP at {cdp_url}")

        # Use browser-level WebSocket for per_worker_tabs mode
        # This enables sessionId routing to dedicated tabs
        use_browser_ws = self.config.cdp_isolation == "per_worker_tabs"

        self._cdp = CDPClient(
            ws_url=cdp_url,
            max_retries=self.config.cdp_reconnect_max_retries,
            initial_delay=self.config.cdp_reconnect_base_delay_s,
            use_browser_websocket=use_browser_ws,
        )

        # Wait for CDP to be ready
        t0 = time.monotonic()
        if not await self._cdp.wait_for_ready(timeout=60.0):
            raise CDPConnectionError(f"CDP not ready at {cdp_url}")
        wait_ready_time = time.monotonic() - t0

        # Clean up stale tabs before connecting (only in single_worker mode)
        t1 = time.monotonic()
        if self.config.cdp_isolation == "single_worker":
            await self._cdp.cleanup_stale_tabs()
        cleanup_time = time.monotonic() - t1

        # Wait for new tab to register (Chrome needs time to update target list)
        await asyncio.sleep(1.0)

        # Connect to a page target
        t2 = time.monotonic()
        await self._cdp.connect()
        connect_time = time.monotonic() - t2

        # Per-worker tabs mode: create a dedicated tab for this env
        if self.config.cdp_isolation == "per_worker_tabs":
            try:
                # Create dedicated tab for this env
                result = await self._cdp.send("Target.createTarget", {"url": "about:blank"})
                self._target_id = result.get("targetId")

                # Attach session to our tab
                attach_result = await self._cdp.send("Target.attachToTarget", {
                    "targetId": self._target_id,
                    "flatten": True,
                })
                self._session_id = attach_result.get("sessionId")

                # Enable required domains on the new session
                await self._enable_cdp_domains()

                logger.info(
                    f"Env {self.env_id} created dedicated tab {self._target_id} "
                    f"(session={self._session_id})"
                )
            except Exception as e:
                logger.warning(f"Env {self.env_id} failed to create dedicated tab: {e}")
                # Fall back to using the main tab
                self._target_id = None
                self._session_id = None
        else:
            # Single worker mode - use main tab
            self._target_id = None
            self._session_id = None

        # Set desktop viewport for SWE-bench tasks
        # Pass session_id for per_worker_tabs mode
        t3 = time.monotonic()
        session_id = self._session_id if self.config.cdp_isolation == "per_worker_tabs" else None
        await self._cdp.set_desktop_mode(
            width=self.config.screenshot_max_width,
            height=self.config.screenshot_max_height,
            session_id=session_id,
        )
        desktop_mode_time = time.monotonic() - t3

        total_connect_time = time.monotonic() - connect_start
        logger.info(
            f"Env {self.env_id} _connect_cdp complete: "
            f"total={total_connect_time:.1f}s, wait_ready={wait_ready_time:.1f}s, "
            f"cleanup={cleanup_time:.1f}s, connect={connect_time:.1f}s, "
            f"desktop_mode={desktop_mode_time:.1f}s"
        )

        # Update Ray metric
        if self._cdp_connected_gauge:
            self._cdp_connected_gauge.set(1)

    async def _connect_via_pool(self) -> None:
        """
        Connect via shared CDPPool instead of creating own CDPClient.

        This is the preferred mode for parallel rollouts as it:
        1. Uses a single WebSocket connection to the browser
        2. Provides isolated BrowserContexts via sessionId routing
        3. Avoids connection contention between parallel EnvActors
        """
        connect_start = time.monotonic()
        logger.info(f"Env {self.env_id} acquiring BrowserContext from CDPPool")

        try:
            # Acquire isolated BrowserContext from pool
            ctx_info = await ray.get(
                self._cdp_pool_handle.acquire_context.remote("about:blank")
            )
            self._pool_context_info = ctx_info
            self._session_id = ctx_info["session_id"]
            self._target_id = ctx_info["target_id"]

            # Set desktop viewport via pool
            await ray.get(
                self._cdp_pool_handle.set_desktop_mode.remote(
                    width=self.config.screenshot_max_width,
                    height=self.config.screenshot_max_height,
                    session_id=self._session_id,
                )
            )

            connect_time = time.monotonic() - connect_start
            logger.info(
                f"Env {self.env_id} acquired BrowserContext from pool: "
                f"context_id={ctx_info['context_id']}, session_id={self._session_id}, "
                f"total={connect_time:.2f}s"
            )

            # Update Ray metric
            if self._cdp_connected_gauge:
                self._cdp_connected_gauge.set(1)

        except Exception as e:
            logger.error(f"Env {self.env_id} failed to acquire BrowserContext: {e}")
            raise CDPConnectionError(f"Failed to acquire BrowserContext: {e}")

    async def _release_pool_context(self) -> None:
        """Release BrowserContext back to pool when done."""
        if self._pool_context_info is None or self._cdp_pool_handle is None:
            return

        try:
            context_id = self._pool_context_info.get("context_id")
            if context_id:
                await ray.get(
                    self._cdp_pool_handle.release_context.remote(context_id)
                )
                logger.debug(f"Env {self.env_id} released BrowserContext {context_id}")
        except Exception as e:
            logger.warning(f"Env {self.env_id} failed to release BrowserContext: {e}")
        finally:
            self._pool_context_info = None
            self._session_id = None
            self._target_id = None

    async def _reset_environment(self) -> None:
        """
        Reset environment between episodes using mode-appropriate strategy.

        For CDPPool mode (shared pool):
        - Release current BrowserContext and acquire a fresh one
        - Much faster than userspace reboot (~1-2s vs 10-15s)

        For per_worker_tabs mode (shared emulator):
        - Only cleanup and recreate our dedicated tab
        - Does NOT reboot emulator (would kill other workers on same sidecar)

        For single_worker mode (exclusive emulator):
        - Full userspace reboot (~10-15s) to clear all app state
        - Restarts Android userspace without kernel restart
        - Re-establishes CDP connection after reboot

        This mode distinction is critical for multi-worker setups where workers
        share an emulator via per_worker_tabs.
        """
        # CDPPool mode: release and re-acquire BrowserContext (fastest)
        if self._cdp_pool_handle is not None and self._pool_context_info is not None:
            logger.info(f"Env {self.env_id} resetting via CDPPool (release + re-acquire)")
            reset_start = time.monotonic()

            # Release current context
            await self._release_pool_context()

            # Acquire fresh context
            ctx_info = await ray.get(
                self._cdp_pool_handle.acquire_context.remote("about:blank")
            )
            self._pool_context_info = ctx_info
            self._session_id = ctx_info["session_id"]
            self._target_id = ctx_info["target_id"]

            # Set desktop viewport
            await ray.get(
                self._cdp_pool_handle.set_desktop_mode.remote(
                    width=self.config.screenshot_max_width,
                    height=self.config.screenshot_max_height,
                    session_id=self._session_id,
                )
            )

            reset_time = time.monotonic() - reset_start
            logger.info(
                f"Env {self.env_id} CDPPool reset complete in {reset_time:.2f}s "
                f"(new context_id={ctx_info['context_id']})"
            )
            return

        if self.config.cdp_isolation == "per_worker_tabs":
            # SHARED EMULATOR: Only cleanup our tab, don't reboot
            # Userspace reboot would break other EnvActors on the same sidecar
            logger.info(f"Env {self.env_id} resetting tab for new episode (per_worker_tabs mode)")
            await self._cleanup_and_recreate_tab()
            return

        # SINGLE_WORKER MODE: Full userspace reboot
        reset_start = time.monotonic()
        logger.info(f"Env {self.env_id} resetting for new episode via userspace reboot")

        # Close existing CDP connection before reboot
        t0 = time.monotonic()
        if self._cdp is not None:
            try:
                await self._cdp.close()
            except Exception:
                pass
            self._cdp = None
        cdp_close_time = time.monotonic() - t0

        # Parse CDP URL to get host and port
        # URL format: ws://host:port/devtools/... or ws://host:port
        cdp_url = self._cdp_url
        try:
            from urllib.parse import urlparse
            parsed = urlparse(cdp_url)
            cdp_host = parsed.hostname or "localhost"
            cdp_port = parsed.port or 9224
        except Exception:
            cdp_host = "localhost"
            cdp_port = 9224

        # Get ADB host (format: host:port like "localhost:5555")
        adb_host = self._adb_host or self.config.adb_host or "localhost:5555"

        t1 = time.monotonic()

        # Check if we should skip ADB-based reset (use CDP-only reset)
        if self.config.skip_adb_reset:
            # CDP-only reset: just navigate to about:blank
            logger.info(f"Env {self.env_id} using CDP-only reset (skip_adb_reset=True)")
            try:
                # Reconnect CDP
                await self._connect_cdp()
                # Navigate to blank page
                session_id = self._session_id if self.config.cdp_isolation == "per_worker_tabs" else None
                await self._cdp.send(
                    "Page.navigate",
                    params={"url": "about:blank"},
                    session_id=session_id
                )
                # Small delay for navigation
                await asyncio.sleep(0.5)
                userspace_reboot_time = time.monotonic() - t1
                logger.info(
                    f"Env {self.env_id} CDP-only reset completed in {userspace_reboot_time:.1f}s"
                )
                return  # Early return - skip the normal reset flow
            except Exception as e:
                logger.error(f"Env {self.env_id} CDP-only reset failed: {e}")
                raise CDPDisconnectError(f"CDP-only reset failed: {e}")

        # Perform userspace reboot with fallback to app reset
        success, metrics = await userspace_reset_environment(
            adb_host=adb_host,
            cdp_host=cdp_host,
            cdp_port=cdp_port,
            userspace_reboot_timeout_s=self.config.userspace_reboot_timeout_s,
            cdp_reconnect_max_retries=self.config.cdp_reconnect_max_retries,
            cdp_reconnect_base_delay_s=self.config.cdp_reconnect_base_delay_s,
            browser_package="com.wootzapp.web",
            browser_activity="com.aspect.chromium.ChromiumMain",
            initial_url="about:blank",
        )
        userspace_reboot_time = time.monotonic() - t1

        if not success:
            logger.error(
                f"Env {self.env_id} reset failed after userspace reboot "
                f"(took {metrics.reset_time_ms}ms, CDP attempts: {metrics.cdp_reconnect_attempts})"
            )
            raise CDPDisconnectError("Environment reset failed")

        logger.info(
            f"Env {self.env_id} userspace_reset completed in {userspace_reboot_time:.1f}s "
            f"(reboot={metrics.userspace_reboot_success}, "
            f"app_fallback={metrics.app_reset_fallback}, "
            f"CDP attempts={metrics.cdp_reconnect_attempts})"
        )

        # Re-establish CDP connection after successful reboot
        t2 = time.monotonic()
        await self._connect_cdp()
        cdp_reconnect_time = time.monotonic() - t2

        total_reset_time = time.monotonic() - reset_start
        logger.info(
            f"Env {self.env_id} _reset_environment complete: "
            f"total={total_reset_time:.1f}s, cdp_close={cdp_close_time:.1f}s, "
            f"userspace_reboot={userspace_reboot_time:.1f}s, cdp_reconnect={cdp_reconnect_time:.1f}s"
        )

    async def _enable_cdp_domains(self) -> None:
        """Enable all required CDP domains on current session.

        Called after attaching to a tab in per_worker_tabs mode.
        For single_worker mode, domains are enabled by CDPClient.connect().
        """
        if not self._cdp:
            raise CDPDisconnectError("CDP not connected for domain enable")

        session_id = self._session_id if self.config.cdp_isolation == "per_worker_tabs" else None

        # Core domains
        await self._cdp.send("Page.enable", session_id=session_id)
        await self._cdp.send("DOM.enable", session_id=session_id)
        await self._cdp.send("Runtime.enable", session_id=session_id)

        # Accessibility for semantic rewards
        await self._cdp.send("Accessibility.enable", session_id=session_id)

        # Network for cookie clearing (used in tab reset)
        await self._cdp.send("Network.enable", session_id=session_id)

        # Storage for data clearing (optional, may not be available)
        try:
            await self._cdp.send("Storage.enable", session_id=session_id)
        except Exception:
            logger.debug("Storage.enable not available (older Chrome)")

    async def _cleanup_and_recreate_tab(self) -> None:
        """
        Reset for per_worker_tabs mode: clear storage and create fresh tab.

        This is used when multiple EnvActors share a browser. Instead of
        rebooting the emulator (which would kill all workers), we:
        1. Clear browser-level storage (cookies, localStorage, IndexedDB)
        2. Close our dedicated tab
        3. Create a new tab with fresh state
        """
        if not self._cdp:
            raise CDPDisconnectError("CDP not connected for tab cleanup")

        # Step 1: Clear browser-level storage before closing tab
        # This ensures isolation between episodes
        if self._session_id:
            try:
                # Clear all cookies
                await self._cdp.send("Network.clearBrowserCookies", session_id=self._session_id)
                logger.debug(f"Env {self.env_id} cleared browser cookies")

                # Clear storage for current origin if we have one
                try:
                    doc = await self._cdp.get_document(session_id=self._session_id)
                    url = doc.get("root", {}).get("documentURL", "")
                    if url and not url.startswith("about:"):
                        from urllib.parse import urlparse
                        parsed = urlparse(url)
                        origin = f"{parsed.scheme}://{parsed.netloc}"
                        await self._cdp.send("Storage.clearDataForOrigin", {
                            "origin": origin,
                            "storageTypes": "all",
                        }, session_id=self._session_id)
                        logger.debug(f"Env {self.env_id} cleared storage for {origin}")
                except Exception as e:
                    logger.debug(f"Storage clear for origin failed (expected on about:blank): {e}")
            except Exception as e:
                logger.warning(f"Env {self.env_id} storage clear failed: {e}")

        # Step 2: Close existing tab
        if self._target_id:
            try:
                await self._cdp.send("Target.closeTarget", {"targetId": self._target_id})
                logger.debug(f"Env {self.env_id} closed tab {self._target_id}")
            except Exception as e:
                logger.warning(f"Env {self.env_id} tab close failed: {e}")

        # Step 3: Create fresh tab
        result = await self._cdp.send("Target.createTarget", {"url": "about:blank"})
        self._target_id = result.get("targetId")

        # Step 4: Attach to new tab
        attach_result = await self._cdp.send("Target.attachToTarget", {
            "targetId": self._target_id,
            "flatten": True,
        })
        self._session_id = attach_result.get("sessionId")

        # Step 5: Enable all required domains on new session
        await self._enable_cdp_domains()

        # Step 6: Set desktop viewport for the new tab
        await self._cdp.set_desktop_mode(
            width=self.config.screenshot_max_width,
            height=self.config.screenshot_max_height,
            session_id=self._session_id,
        )

        logger.info(f"Env {self.env_id} created fresh tab {self._target_id} (session={self._session_id})")

    async def _load_task(self, task_payload: dict[str, Any]) -> None:
        """Load task by navigating to dev server URL via dispatcher."""
        if self._cdp is None:
            raise CDPDisconnectError("CDP not connected")

        serve_url = task_payload.get("serve_url")
        serve_port = int(task_payload.get("serve_port", 8000))
        if not serve_url:
            # Default: task container running on standard port
            task_id = self.current_task_id
            if task_id:
                # Convert task_id format (double underscore → hyphen)
                container_name = task_id.replace("__", "-")
                serve_url = f"http://{container_name}:{serve_port}"
            else:
                serve_url = f"http://localhost:{serve_port}"
        else:
            # Normalize relative visual_test_url paths (e.g., "/admin/") for SWE-bench
            if serve_url.startswith("/"):
                task_id = self.current_task_id
                container_name = task_id.replace("__", "-") if task_id else "localhost"
                serve_url = f"http://{container_name}:{serve_port}{serve_url}"
            elif not serve_url.startswith(("http://", "https://")):
                task_id = self.current_task_id
                container_name = task_id.replace("__", "-") if task_id else "localhost"
                serve_url = f"http://{container_name}:{serve_port}/{serve_url.lstrip('/')}"

        logger.info(f"Env {self.env_id} navigating to {serve_url}")

        # Route through dispatcher for queue separation
        op = Operation(
            op_type=OperationType.NAVIGATE,
            payload={"url": serve_url, "wait_time": 5.0},
        )
        await self._op_dispatcher.submit_and_wait(op, timeout=60.0)

    async def _capture_obs(self) -> ObsRef:
        """Capture screenshot via dispatcher and return observation reference."""
        if self._cdp is None:
            raise CDPDisconnectError("CDP not connected")

        # Route screenshot capture through dispatcher (high-priority queue)
        op = Operation(
            op_type=OperationType.SCREENSHOT,
            payload={},
        )
        result = await self._op_dispatcher.submit_and_wait(op, timeout=10.0)
        screenshot_b64 = result.get("screenshot_b64", "")

        if not screenshot_b64:
            raise CDPDisconnectError("Screenshot capture failed")

        # Save to local path (WebP for compression)
        screenshot_dir = Path(f"/tmp/rollout/screenshots/{self.env_id}")
        screenshot_dir.mkdir(parents=True, exist_ok=True)
        screenshot_path = screenshot_dir / f"epoch{self.epoch}_step{self.step_id}.webp"

        # Convert PNG to WebP (smaller)
        png_bytes = base64.b64decode(screenshot_b64)
        img = Image.open(BytesIO(png_bytes))

        # Resize if needed
        max_w, max_h = self.config.screenshot_max_width, self.config.screenshot_max_height
        if img.width > max_w or img.height > max_h:
            img.thumbnail((max_w, max_h))

        img.save(screenshot_path, "WEBP", quality=self.config.screenshot_quality)

        # Action repetition detection via perceptual hash
        # Detects when agent is stuck producing identical screenshots
        try:
            current_hash = imagehash.phash(img)
            if self._previous_screenshot_hash is not None:
                # phash difference: 0 = identical, higher = more different
                # Using threshold of 5 to allow minor variations (cursor blink, etc.)
                hash_diff = current_hash - self._previous_screenshot_hash
                if hash_diff <= 5:
                    self._repetition_count += 1
                    logger.debug(
                        f"Env {self.env_id} screenshot repeat detected "
                        f"(count={self._repetition_count}, diff={hash_diff})"
                    )
                    if self._repetition_count >= self._max_repetitions:
                        logger.warning(
                            f"Env {self.env_id} stuck in loop "
                            f"({self._repetition_count} consecutive repeats)"
                        )
                        raise EarlyTerminationSignal("stuck_loop")
                else:
                    # Reset count if screenshot changed
                    self._repetition_count = 0
            self._previous_screenshot_hash = current_hash
        except EarlyTerminationSignal:
            raise  # Re-raise termination signal
        except Exception as e:
            # Don't fail capture if hash computation fails
            logger.debug(f"Env {self.env_id} perceptual hash failed: {e}")

        # Get current URL (use session_id for per_worker_tabs mode)
        try:
            session_id = self._session_id if self.config.cdp_isolation == "per_worker_tabs" else None
            doc = await self._cdp.get_document(session_id=session_id)
            url = doc.get("root", {}).get("documentURL", "")
        except Exception as e:
            logger.warning(f"Env {self.env_id} failed to get URL: {e}")
            url = ""

        return ObsRef(
            env_id=self.env_id,
            episode_epoch=self.epoch,
            step_id=self.step_id,
            screenshot_path=str(screenshot_path),
            url=url,
        )

    async def _apply_action(self, action: ActionSpec) -> dict[str, Any]:
        """Execute action via dispatcher and collect signals."""
        if self._cdp is None:
            raise CDPDisconnectError("CDP not connected")

        result: dict[str, Any] = {"reward": 0.0, "signals": {}, "info": {}}

        try:
            # Route action execution through dispatcher (EXECUTE queue)
            if action.type == ActionType.CLICK:
                x, y = action.x or 0, action.y or 0
                op = Operation(
                    op_type=OperationType.EXECUTE,
                    payload={"js": f"document.elementFromPoint({x}, {y})?.click()"},
                )
                await self._op_dispatcher.submit_and_wait(op, timeout=30.0)
            elif action.type == ActionType.TYPE:
                text = action.text or ""
                encoded_text = json.dumps(text)
                op = Operation(
                    op_type=OperationType.EXECUTE,
                    payload={
                        "js": (
                            "const el = document.activeElement;"
                            "if (el) {"
                            f"el.value = {encoded_text};"
                            "el.dispatchEvent(new Event('input', { bubbles: true }));"
                            "el.dispatchEvent(new Event('change', { bubbles: true }));"
                            "}"
                        )
                    },
                )
                await self._op_dispatcher.submit_and_wait(op, timeout=30.0)
            elif action.type == ActionType.SCROLL:
                # Convert direction/amount to x/y delta (Issue 2D fix)
                dx, dy = 0, 0
                amount = action.amount or 100  # Default scroll amount in pixels
                if action.direction == "up":
                    dy = -amount
                elif action.direction == "down":
                    dy = amount
                elif action.direction == "left":
                    dx = -amount
                elif action.direction == "right":
                    dx = amount
                else:
                    # Fallback to raw x/y if direction not specified
                    dx, dy = action.x or 0, action.y or 0

                op = Operation(
                    op_type=OperationType.EXECUTE,
                    payload={"js": f"window.scrollBy({dx}, {dy})"},
                )
                await self._op_dispatcher.submit_and_wait(op, timeout=30.0)
            elif action.type == ActionType.NAVIGATE:
                if action.url:
                    op = Operation(
                        op_type=OperationType.NAVIGATE,
                        payload={"url": action.url, "wait_time": 3.0},
                    )
                    await self._op_dispatcher.submit_and_wait(op, timeout=60.0)
            elif action.type == ActionType.NOOP:
                await asyncio.sleep(0.5)
            elif action.type == ActionType.SUBMIT:
                # Design2Code HTML submission - evaluation handled by step_external
                # Here we just capture the current state
                pass
            # FINISH and ABORT handled by caller

            # Wait for page to settle
            await asyncio.sleep(0.5)

            # Collect ChromiumRL signals via EVAL queue
            #
            # DESIGN NOTE: Step rewards use ChromiumRL (fast, CDP-based) not ground-truth
            # metrics (slow, requires reference images). This is intentional:
            # - Step rewards: ChromiumRL absolute quality (ms latency, for RL signal)
            # - Episode-end: Ground-truth metrics via RewardCollector (seconds, for evaluation)
            #
            # Ground-truth (CLIP, block match, text match) requires loading reference images
            # and running expensive comparisons - not suitable for step-level feedback.
            # See w8_rl/openhands/reward_collector.py for episode-end ground-truth.
            try:
                op = Operation(
                    op_type=OperationType.EVAL,
                    payload={},
                )
                eval_result = await self._op_dispatcher.submit_and_wait(op, timeout=60.0)
                signals = eval_result.get("signals", {})
                result["signals"] = signals

                # Compute reward from signals (absolute quality of current state)
                from w8_rl.rewards.chromiumrl import compute_chromiumrl_absolute_quality
                chromiumrl_reward = compute_chromiumrl_absolute_quality(signals)
                result["reward"] = chromiumrl_reward.total
                result["reward_breakdown"] = {
                    "layout_timing": chromiumrl_reward.layout_timing,
                    "cls_attribution": chromiumrl_reward.cls_attribution,
                    "compositor": chromiumrl_reward.compositor,
                    "touch_fidelity": chromiumrl_reward.touch_fidelity,
                }
                logger.debug(
                    f"Env {self.env_id} step reward: {chromiumrl_reward.total:.4f} "
                    f"(layout={chromiumrl_reward.layout_timing:.2f}, "
                    f"cls={chromiumrl_reward.cls_attribution:.2f}, "
                    f"comp={chromiumrl_reward.compositor:.2f}, "
                    f"touch={chromiumrl_reward.touch_fidelity:.2f})"
                )
            except ImportError:
                logger.debug("ChromiumRL signals module not available")
            except Exception as e:
                logger.warning(f"Env {self.env_id} ChromiumRL reward computation failed: {e}")

            # Capture post-action screenshot via dispatcher (already uses SCREENSHOT queue)
            obs_ref = await self._capture_obs()
            result["screenshot_path"] = obs_ref.screenshot_path
            result["url"] = obs_ref.url

        except Exception as e:
            # Check if this is a CDP disconnect
            if "closed" in str(e).lower() or "connection" in str(e).lower():
                raise CDPDisconnectError(str(e))
            raise

        return result

    async def _execute_dispatched_operation(self, operation: Operation) -> Any:
        """
        Execute a dispatched CDP operation.

        Routes operations to appropriate CDP methods based on type.
        Called by OperationDispatcher workers.

        Supports two modes:
        1. CDPPool mode (cdp_pool_handle set): Uses shared pool for all operations
        2. Legacy mode: Uses local CDPClient with session_id routing

        Args:
            operation: The operation to execute

        Returns:
            Operation result
        """
        payload = operation.payload

        # Determine which mode we're in and get session_id
        using_pool = self._cdp_pool_handle is not None and self._pool_context_info is not None
        session_id = self._session_id  # Set in both pool and legacy modes

        if operation.op_type == OperationType.NAVIGATE:
            url = payload.get("url", "")
            wait_time = payload.get("wait_time", 5.0)
            if using_pool:
                await ray.get(
                    self._cdp_pool_handle.navigate.remote(url, wait_time, session_id)
                )
            elif self._cdp:
                await self._cdp.navigate(url, wait_time=wait_time, session_id=session_id)
            return {"url": url}

        elif operation.op_type == OperationType.SCREENSHOT:
            if using_pool:
                screenshot_b64 = await ray.get(
                    self._cdp_pool_handle.capture_screenshot.remote(session_id)
                )
                return {"screenshot_b64": screenshot_b64}
            elif self._cdp:
                screenshot_b64 = await self._cdp.capture_screenshot(
                    format="png",
                    session_id=session_id,
                )
                return {"screenshot_b64": screenshot_b64}
            return {}

        elif operation.op_type == OperationType.EXECUTE:
            js_code = payload.get("js", "")
            if using_pool:
                result = await ray.get(
                    self._cdp_pool_handle.evaluate.remote(js_code, session_id)
                )
                return {"result": result}
            elif self._cdp:
                result = await self._cdp.evaluate(js_code, session_id=session_id)
                return {"result": result}
            return {}

        elif operation.op_type == OperationType.EVAL:
            # Eval operations for reward computation
            # NOTE: ChromiumRL signals collection requires direct CDP access
            # For pool mode, we need to collect via the pool's send method
            if using_pool:
                from w8_rl.rewards.chromiumrl import collect_all_chromiumrl_signals_via_pool
                signals = await collect_all_chromiumrl_signals_via_pool(
                    self._cdp_pool_handle, session_id
                )

                # Collect DOM hash for early stop detection
                try:
                    import hashlib
                    js_fingerprint = """
                    (function() {
                        const body = document.body;
                        if (!body) return '';
                        const htmlLen = body.innerHTML.length;
                        const textLen = body.textContent.length;
                        const childCount = body.childElementCount;
                        const scrollY = window.scrollY || 0;
                        return `${htmlLen}:${textLen}:${childCount}:${scrollY}`;
                    })()
                    """
                    result = await ray.get(
                        self._cdp_pool_handle.evaluate.remote(js_fingerprint, session_id)
                    )
                    fingerprint = result.get("result", {}).get("value", "")
                    dom_hash = hashlib.md5(fingerprint.encode()).hexdigest()[:16]
                    signals["dom_hash"] = dom_hash
                except Exception as e:
                    logger.debug(f"Failed to collect DOM hash: {e}")

                return {"signals": signals}

            elif self._cdp:
                from w8_rl.rewards.chromiumrl import collect_all_chromiumrl_signals
                signals = await collect_all_chromiumrl_signals(self._cdp, session_id=session_id)

                # Also collect DOM hash for early stop detection (DomProgressStopPolicy)
                # Use a stable fingerprint based on body content, not Python's salted hash()
                try:
                    import hashlib
                    # Get body innerHTML length + textContent for a stable fingerprint
                    # This is fast and captures meaningful DOM changes
                    js_fingerprint = """
                    (function() {
                        const body = document.body;
                        if (!body) return '';
                        const htmlLen = body.innerHTML.length;
                        const textLen = body.textContent.length;
                        const childCount = body.childElementCount;
                        // Include scroll position to detect navigation changes
                        const scrollY = window.scrollY || 0;
                        return `${htmlLen}:${textLen}:${childCount}:${scrollY}`;
                    })()
                    """
                    result = await self._cdp.send(
                        "Runtime.evaluate",
                        {
                            "expression": js_fingerprint,
                            "returnByValue": True,
                        },
                        session_id=session_id,
                    )
                    fingerprint = result.get("result", {}).get("value", "")
                    # Use MD5 for stable, deterministic hash
                    dom_hash = hashlib.md5(fingerprint.encode()).hexdigest()[:16]
                    signals["dom_hash"] = dom_hash
                except Exception as e:
                    logger.debug(f"Failed to collect DOM hash: {e}")

                return {"signals": signals}
            return {}

        else:
            logger.warning(f"Unknown operation type: {operation.op_type}")
            return {}

    async def _cleanup_tab(self) -> None:
        """Clean up owned tab on shutdown (for per_worker_tabs mode)."""
        if self._target_id and self._cdp:
            try:
                await self._cdp.send("Target.closeTarget", {"targetId": self._target_id})
                logger.debug(f"Env {self.env_id} closed dedicated tab {self._target_id}")
            except Exception as e:
                logger.warning(f"Env {self.env_id} tab cleanup failed: {e}")
            finally:
                self._target_id = None
                self._session_id = None

    async def cleanup(self) -> None:
        """Clean up resources."""
        # Stop operation dispatcher (drain before stop)
        if self._op_dispatcher._running:
            await self._op_dispatcher.drain(timeout_s=10.0)
        self._op_dispatcher.stop()

        # Release pool context if using CDPPool
        if self._cdp_pool_handle is not None and self._pool_context_info is not None:
            await self._release_pool_context()

        # Clean up dedicated tab if in per_worker_tabs mode (legacy)
        await self._cleanup_tab()

        if self._cdp is not None:
            try:
                await self._cdp.close()
            except Exception as e:
                logger.warning(f"Env {self.env_id} cleanup error: {e}")
            self._cdp = None

    def start(self) -> None:
        """Start the episode loop."""
        if self._running:
            return
        self._running = True
        self._loop_task = asyncio.create_task(self._episode_loop())

    def stop(self) -> None:
        """Stop the episode loop."""
        self._running = False
        if self._loop_task:
            self._loop_task.cancel()
            self._loop_task = None

    def get_stats(self) -> dict:
        """Get actor statistics."""
        return {
            "env_id": self.env_id,
            "state": self.state.value,
            "epoch": self.epoch,
            "step_id": self.step_id,
            "total_steps": self.metrics.total_steps,
            "total_episodes": self.metrics.total_episodes,
            "stale_actions": self.metrics.stale_actions,
            "out_of_order_actions": self.metrics.out_of_order_actions,
            "duplicate_actions": self.metrics.duplicate_actions,
            "cdp_disconnects": self.metrics.cdp_disconnects,
            "action_timeouts": self.metrics.action_timeouts,
            "avg_step_time_ms": self.metrics.get_avg_step_time_ms(),
            "op_dispatcher": self._op_dispatcher.get_stats(),
        }

    # =========================================================================
    # External Sync API (OpenEnv/SkyRL interfaces)
    # =========================================================================
    #
    # These methods provide a synchronous execution path for external policies
    # (OpenEnv HTTP, SkyRL adapter). Unlike the async rollout path, these:
    # - Return ObsRef directly (don't push to InferenceRouter)
    # - Validate epoch/step_id on every call
    # - Are blocking (caller waits for result)
    #
    # This is a PARALLEL execution path to the async rollout system.

    async def reset_external(
        self,
        task_payload: dict[str, Any],
    ) -> tuple["ObsRef", int, int]:
        """
        Reset environment for external policy use.

        Unlike start_episode(), this method:
        - Returns (obs_ref, epoch, step_id) directly
        - Does NOT submit to InferenceRouter
        - Is meant for OpenEnv/SkyRL sync interfaces

        Args:
            task_payload: Task configuration dict with:
                - task_id: Task identifier
                - serve_url: URL of task container (optional)
                - serve_port: Port of task container (optional)
                - max_steps: Episode horizon (optional)

        Returns:
            Tuple of (obs_ref, epoch, step_id) for the initial observation
        """
        if self.state not in (EnvState.READY, EnvState.BOOTING, EnvState.DEGRADED):
            raise RuntimeError(
                f"Env {self.env_id} reset_external invalid state {self.state}"
            )
        if self._permanently_degraded:
            raise RuntimeError(
                f"Env {self.env_id} permanently degraded - create new actor"
            )

        # Ensure external mode has a live CDP connection + dispatcher
        # (idle actors may have stopped dispatcher during close_external)
        # SKIP_CDP allows SWE-bench training without browser
        skip_cdp = os.environ.get("SKIP_CDP", "").lower() in ("1", "true", "yes")
        if self._cdp is None and not skip_cdp:
            await self._connect_cdp()
        if not self._op_dispatcher._running:
            self._op_dispatcher.start(self._execute_dispatched_operation)

        # Extract task_id from payload
        task_id = task_payload.get("task_id", f"external_{self.env_id}")

        # Increment epoch for new episode
        self.epoch += 1
        self.step_id = 0
        self.action_received_for_step = False
        self.transitions = []
        self.current_task_id = task_id
        self.current_task_payload = task_payload
        self.episode_start_time = time.monotonic()
        self.metrics.total_episodes += 1

        # Enable external mode - prevents async loop from interfering
        self._using_external_mode = True

        # Extract max_steps from payload
        self.max_steps = int(task_payload.get("max_steps", self.config.max_steps))

        # Reset early stop policy
        self._early_stop.reset()

        task_type = task_payload.get("task_type", "unknown")
        logger.info(
            f"Env {self.env_id} reset_external: epoch={self.epoch}, "
            f"task={task_id}, task_type={task_type}"
        )

        # Transition: -> RESETTING
        self.state = EnvState.RESETTING

        try:
            # SKIP_CDP mode for SWE-bench (no browser needed)
            if skip_cdp:
                logger.info(f"Env {self.env_id} reset_external (SKIP_CDP): skipping browser operations")
                self.state = EnvState.OBSERVING
                # Create minimal ObsRef for SWE-bench
                obs_ref = ObsRef(
                    env_id=self.env_id,
                    episode_epoch=self.epoch,
                    step_id=self.step_id,
                    screenshot_path="",
                    url="",
                )
            else:
                # Profile each operation for performance debugging
                t0 = time.monotonic()
                await self._reset_environment()
                reset_time = time.monotonic() - t0

                t1 = time.monotonic()
                await self._load_task(task_payload)
                load_time = time.monotonic() - t1

                # Capture initial observation (but don't submit to router)
                self.state = EnvState.OBSERVING
                t2 = time.monotonic()
                obs_ref = await self._capture_obs()
                capture_time = time.monotonic() - t2

                total_time = time.monotonic() - t0
                logger.info(
                    f"Env {self.env_id} reset_external complete: "
                    f"total={total_time:.1f}s, reset={reset_time:.1f}s, "
                    f"load={load_time:.1f}s, capture={capture_time:.1f}s"
                )

            # Save for transition recording
            self._current_obs_ref = obs_ref

            # Transition: OBSERVING -> WAITING_ACTION
            self.state = EnvState.WAITING_ACTION

            return (obs_ref, self.epoch, self.step_id)

        except CDPDisconnectError as e:
            logger.error(f"Env {self.env_id} reset_external CDP disconnect: {e}")
            self._mark_permanently_degraded("cdp_disconnect", str(e))
            raise
        except Exception as e:
            logger.error(f"Env {self.env_id} reset_external failed: {e}")
            self._mark_permanently_degraded("reset_external_failed", str(e))
            raise

    async def step_external(
        self,
        action: str,
        epoch: int,
        step_id: int,
    ) -> tuple["ObsRef", float, bool, dict[str, Any]]:
        """
        Execute action for external policy use.

        Unlike receive_action(), this method:
        - Validates epoch/step_id strictly (raises on mismatch)
        - Returns (obs_ref, reward, done, info) directly
        - Does NOT submit to InferenceRouter
        - Is meant for OpenEnv/SkyRL sync interfaces

        Args:
            action: Action string (parsed by ActionSpec)
            epoch: Expected epoch (must match self.epoch)
            step_id: Expected step_id (must match self.step_id)

        Returns:
            Tuple of (obs_ref, reward, done, info)

        Raises:
            ValueError: If epoch/step_id mismatch
            CDPDisconnectError: If CDP connection lost
        """
        # Strict epoch/step_id validation
        if epoch != self.epoch:
            raise ValueError(
                f"Epoch mismatch: expected {self.epoch}, got {epoch}"
            )
        if step_id != self.step_id:
            raise ValueError(
                f"Step ID mismatch: expected {self.step_id}, got {step_id}"
            )

        if self.state != EnvState.WAITING_ACTION:
            # In external mode, if state is READY it means reset_external wasn't called
            # This is a fatal error - raise instead of continuing with empty payload
            if self.state == EnvState.READY:
                raise RuntimeError(
                    f"Env {self.env_id} step_external called in READY state. "
                    f"Call reset_external first to initialize the episode."
                )
            logger.warning(
                f"Env {self.env_id} step_external called in state {self.state}"
            )

        # Defensive check: ensure payload was set
        if not self.current_task_payload:
            raise RuntimeError(
                f"Env {self.env_id} step_external called with empty task payload. "
                f"This usually means reset_external wasn't called or state was corrupted."
            )

        step_start = time.monotonic()
        self.state = EnvState.ACTING

        try:
            # Parse action string to ActionSpec
            action_spec = self._parse_action_string(action)
            logger.debug(
                f"Env {self.env_id} step: action_type={action_spec.type.value}, "
                f"content_len={len(action_spec.content) if action_spec.content else 0}"
            )

            # Check for terminal actions
            if action_spec.type in (ActionType.FINISH, ActionType.ABORT):
                if self._is_design2code_task():
                    raise RuntimeError(
                        "Design2Code episode ended without submit "
                        f"(action={action_spec.type.value})"
                    )
                # Terminal action - return done=True
                self.state = EnvState.TERMINATING

                # Use current observation as final
                final_obs = self._current_obs_ref or ObsRef(
                    env_id=self.env_id,
                    episode_epoch=self.epoch,
                    step_id=self.step_id,
                    screenshot_path="",
                    url="",
                )

                info = {
                    "termination_reason": action_spec.type.value,
                    "total_steps": self.step_id,
                }

                # Clean up
                await self._terminate(action_spec.type.value)

                return (final_obs, 0.0, True, info)

            # Check for SUBMIT action
            if action_spec.type == ActionType.SUBMIT:
                self.state = EnvState.TERMINATING

                # Determine task type - use explicit task_type field first, then fallback to heuristics
                task_type = self.current_task_payload.get("task_type", "")
                is_swebench = (
                    task_type == "swe-bench"
                    or bool(self.current_task_payload.get("test_patch"))
                    or bool(self.current_task_payload.get("patch"))
                    or bool(self.current_task_payload.get("repo"))
                )
                is_design2code = (
                    task_type == "design2code"
                    or bool(self.current_task_payload.get("reference_image"))
                    or bool(self.current_task_payload.get("reference_image_path"))
                )

                logger.info(
                    f"Env {self.env_id} SUBMIT: task_type={task_type}, "
                    f"is_swebench={is_swebench}, is_design2code={is_design2code}"
                )

                if is_design2code and not is_swebench:
                    # Design2Code: Evaluate submitted HTML via visual comparison
                    html_content = action_spec.content or ""
                    reward, signals = await self._evaluate_design2code(html_content)
                elif is_swebench:
                    # SWE-bench: Evaluate submitted patch via patch similarity
                    patch_content = action_spec.content or ""
                    reward, signals = await self._evaluate_swebench(patch_content)
                else:
                    # Unknown task type - return 0 reward
                    logger.warning(
                        f"Unknown task type for SUBMIT action. "
                        f"task_type={task_type}, payload_keys={list(self.current_task_payload.keys())}"
                    )
                    reward = 0.0
                    signals = {"error": "unknown_task_type"}

                # Use current observation as final, with evaluation signals
                final_obs = self._current_obs_ref or ObsRef(
                    env_id=self.env_id,
                    episode_epoch=self.epoch,
                    step_id=self.step_id,
                    screenshot_path="",
                    url="",
                )
                # Add evaluation signals to observation
                final_obs.signals.update(signals)

                info = {
                    "termination_reason": "submit",
                    "total_steps": self.step_id,
                    "action": "submit",
                    "evaluation_signals": signals,
                    "reward_breakdown": {
                        "ground_truth": signals.get("ground_truth", {}),
                        "chromiumrl": {
                            k: v for k, v in signals.items()
                            if k not in ("ground_truth", "design2code_official", "visual_similarity", "error", "test_results")
                        },
                        "design2code_official": signals.get("design2code_official"),
                        "test_results": signals.get("test_results"),
                    },
                }

                # Clean up
                await self._terminate("submit")

                return (final_obs, reward, True, info)

            # Execute action via CDP
            result = await self._apply_action(action_spec)

            # Check early termination
            signals = result.get("signals", {})
            done = False
            termination_reason = None

            if self._should_terminate(result):
                done = True
                termination_reason = "early_fail_detected"
                self.metrics.early_terminations += 1
            elif self._early_stop.should_stop(signals, self.step_id, self.max_steps):
                done = True
                termination_reason = "early_stop_policy"
                self.metrics.early_terminations += 1
            elif self.step_id + 1 >= self.max_steps:
                done = True
                termination_reason = "max_steps"

            # Build ActionReady for transition recording
            action_ready = ActionReady(
                env_id=self.env_id,
                episode_epoch=self.epoch,
                step_id=self.step_id,
                action=action_spec,
            )

            # Record transition
            self._record_transition(action_ready, result)

            # Record step metrics
            step_time_ms = int((time.monotonic() - step_start) * 1000)
            self.metrics.record_step(step_time_ms)

            # Advance step
            self.step_id += 1

            # Capture new observation (but don't submit to router)
            self.state = EnvState.OBSERVING
            obs_ref = await self._capture_obs()
            self._current_obs_ref = obs_ref

            if done:
                if self._is_design2code_task():
                    raise RuntimeError(
                        "Design2Code episode ended without submit "
                        f"(reason={termination_reason})"
                    )
                self.state = EnvState.TERMINATING
                await self._terminate(termination_reason or "done")
            else:
                self.state = EnvState.WAITING_ACTION

            # Build info dict
            info = {
                "reward_breakdown": result.get("reward_breakdown", {}),
                "signals": signals,
                "step_time_ms": step_time_ms,
            }
            if termination_reason:
                info["termination_reason"] = termination_reason

            return (obs_ref, result.get("reward", 0.0), done, info)

        except CDPDisconnectError:
            self._mark_permanently_degraded("cdp_disconnect", "step_external")
            raise
        except Exception as e:
            logger.error(f"Env {self.env_id} step_external failed: {e}")
            self._mark_permanently_degraded("step_external_failed", str(e))
            raise

    async def close_external(self) -> None:
        """
        Close environment for external policy use.

        Cleans up resources without waiting for episode loop.
        For OpenEnv/SkyRL sync interfaces.
        """
        logger.info(f"Env {self.env_id} close_external")

        # Disable external mode so async loop can resume normal operation
        self._using_external_mode = False

        # Stop episode loop if running
        self.stop()

        try:
            # Clean up
            await self.cleanup()
        finally:
            # Ensure state returns to READY even if cleanup fails
            self.state = EnvState.READY

    def _parse_action_string(self, action: str) -> ActionSpec:
        """
        Parse action string into ActionSpec.

        Supports:
        - Raw type strings: "finish", "abort", "noop"
        - JSON-formatted: {"type": "click", "x": 100, "y": 200}
        - Tagged JSON format: <action>{"type":"submit","content":"..."}</action>
        - Tagged attribute format: <action type="click" x="100" y="200"/>

        Args:
            action: Action string

        Returns:
            ActionSpec
        """
        action = action.strip()
        import re

        # Try <action>JSON</action> format first (for Design2Code)
        # This handles: <action>{"type":"submit","content":"<html>..."}</action>
        json_tag_match = re.search(
            r'<action[^>]*>(.*?)</action>',
            action,
            re.DOTALL | re.IGNORECASE
        )
        if json_tag_match:
            inner = json_tag_match.group(1).strip()
            if inner.startswith("{"):
                try:
                    data = json.loads(inner)
                    return ActionSpec.from_dict(data)
                except json.JSONDecodeError as e:
                    logger.debug(f"Failed to parse JSON in action tag: {e}")
            # Fallback: many models emit raw HTML inside the action tag that
            # is not valid JSON (unescaped newlines/quotes). If we see HTML,
            # treat it as a submit action and pass the HTML through.
            inner_lower = inner.lower()
            html_idx = inner_lower.find("<html")
            if html_idx != -1:
                html_content = inner[html_idx:]
                return ActionSpec(type=ActionType.SUBMIT, content=html_content)

        # Try raw JSON format
        if action.startswith("{"):
            try:
                data = json.loads(action)
                return ActionSpec.from_dict(data)
            except json.JSONDecodeError:
                pass

        # Try simple type match
        action_lower = action.lower()
        if action_lower in ("finish", "done"):
            return ActionSpec(type=ActionType.FINISH)
        if action_lower in ("abort", "cancel", "quit"):
            return ActionSpec(type=ActionType.ABORT)
        if action_lower in ("noop", "wait", "pass"):
            return ActionSpec(type=ActionType.NOOP)
        if action_lower == "submit":
            # Bare "submit" without content - treat as FINISH
            return ActionSpec(type=ActionType.FINISH)

        # Try to extract from self-closing tagged format <action .../>
        tag_match = re.search(r'<action\s+([^>]+)/?\s*>', action, re.IGNORECASE)
        if tag_match:
            attrs = tag_match.group(1)
            attr_dict: dict[str, Any] = {}

            # Parse type attribute
            type_match = re.search(r'type\s*=\s*["\']?(\w+)["\']?', attrs)
            if type_match:
                attr_dict["type"] = type_match.group(1)

            # Parse numeric attributes
            for attr in ("x", "y", "amount"):
                match = re.search(rf'{attr}\s*=\s*["\']?(-?\d+)["\']?', attrs)
                if match:
                    attr_dict[attr] = int(match.group(1))

            # Parse string attributes
            for attr in ("text", "url", "direction", "content"):
                match = re.search(rf'{attr}\s*=\s*["\']([^"\']*)["\']', attrs)
                if match:
                    attr_dict[attr] = match.group(1)

            if "type" in attr_dict:
                return ActionSpec.from_dict(attr_dict)

        # Default to NOOP if can't parse
        logger.warning(f"Could not parse action string, defaulting to NOOP: {action[:100]}")
        return ActionSpec(type=ActionType.NOOP)

    async def _evaluate_design2code(self, html_content: str) -> tuple[float, dict[str, Any]]:
        """
        Evaluate Design2Code HTML submission.

        Sends the HTML to the emulator via CDP, captures a screenshot, and
        computes Design2Code ground-truth metrics from that rendered output.

        Args:
            html_content: HTML content submitted by the policy

        Returns:
            Tuple of (reward, signals dict)
        """
        enable_ground_truth = os.environ.get("W8RL_D2C_GROUND_TRUTH", "1").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

        if not html_content:
            logger.warning("Empty HTML content submitted for Design2Code evaluation")
            return 0.0, {"error": "empty_html", "visual_similarity": 0.0}

        signals: dict[str, Any] = {}
        try:
            # Load HTML into the browser via CDP
            import base64
            from pathlib import Path

            # Step 1: Capture GOLD signals (Proven SkyRL Pattern)
            reference_html_path = self.current_task_payload.get("reference_html")

            gold_accessibility = None
            session_id = self._session_id if self.config.cdp_isolation == "per_worker_tabs" else None

            if reference_html_path:
                ref_path = Path(reference_html_path)
                if not ref_path.exists():
                    task_id = self.current_task_id or ""
                    alt_path = Path("/home/ray/app/tasks") / task_id / "reference.html"
                    if alt_path.exists():
                        ref_path = alt_path

                if ref_path.exists():
                    try:
                        from w8_rl.rewards.chromiumrl import capture_accessibility_tree
                        logger.info(f"Capturing GOLD signals from {ref_path}")
                        ref_content = ref_path.read_text()
                        ref_b64 = base64.b64encode(ref_content.encode()).decode()
                        ref_url = f"data:text/html;base64,{ref_b64}"

                        if self._cdp:
                            await self._cdp.navigate(ref_url, wait_time=2.0, session_id=session_id)
                            await asyncio.sleep(1.0) # Wait for tree to stabilize
                            gold_result = await capture_accessibility_tree(self._cdp, session_id=session_id)
                            gold_accessibility = gold_result.get("nodes", [])
                            logger.info(f"Successfully captured {len(gold_accessibility)} gold nodes")
                    except Exception as e:
                        logger.warning(f"Failed to capture GOLD signals: {e}")

            # Step 2: Capture GENERATED signals
            html_b64 = base64.b64encode(html_content.encode()).decode()
            data_url = f"data:text/html;base64,{html_b64}"

            if self._cdp:
                # 1. Navigate to warm up renderer
                logger.info("Warming up renderer for evaluation...")
                await self._cdp.navigate(data_url, wait_time=2.0, session_id=session_id)
                await asyncio.sleep(1.0)

                # 2. Capture screenshot if ground truth is enabled
                screenshot_b64 = ""
                if enable_ground_truth:
                    screenshot_b64 = await self._cdp.capture_screenshot(format="png", session_id=session_id)
                    try:
                        screenshot_dir = Path(f"/tmp/rollout/screenshots/{self.env_id}")
                        screenshot_dir.mkdir(parents=True, exist_ok=True)
                        screenshot_path = screenshot_dir / f"eval_epoch{self.epoch}.png"
                        screenshot_path.write_bytes(base64.b64decode(screenshot_b64))
                        signals["screenshot_path"] = str(screenshot_path)
                    except Exception as e:
                        logger.warning(f"Failed to save screenshot: {e}")

                # 3. Enable ChromiumRL tracing
                from w8_rl.rewards.chromiumrl import enable_chromiumrl_tracing
                await enable_chromiumrl_tracing(self._cdp, session_id=session_id)

                # 4. Reload to trigger hooks
                logger.info("Reloading page to trigger ChromiumRL hooks...")
                await self._cdp.send("Page.reload", {}, session_id=session_id)
                await asyncio.sleep(3.0)

                # 5. Collect ChromiumRL signals
                from w8_rl.rewards.chromiumrl import collect_all_chromiumrl_signals
                chromiumrl_signals = await collect_all_chromiumrl_signals(self._cdp, session_id=session_id, strict=True)
                signals.update(chromiumrl_signals)

                # Compute ChromiumRL scores
                from dataclasses import asdict

                from w8_rl.rewards.chromiumrl import compute_chromiumrl_absolute_quality
                chromiumrl_reward = compute_chromiumrl_absolute_quality(chromiumrl_signals)
                signals.update(asdict(chromiumrl_reward))
                signals["chromiumrl_reward_total"] = chromiumrl_reward.total

                # 6. Collect accessibility tree
                from w8_rl.rewards.chromiumrl import capture_accessibility_tree
                generated_result = await capture_accessibility_tree(self._cdp, session_id=session_id)
                current_nodes = generated_result.get("nodes", [])
                signals["accessibility"] = {"nodes": current_nodes, "node_count": len(current_nodes)}

                # Compute REAL Semantic Reward
                if gold_accessibility:
                    from w8_rl.rewards.semantic_reward import compute_semantic_reward
                    sem_reward = compute_semantic_reward(gold_accessibility, current_nodes, strict=False)
                    signals["semantic_reward"] = sem_reward.to_dict()
                    logger.info(f"✅ REAL Semantic Reward Computed: {sem_reward.total:.4f}")

                # 7. Compute ground-truth metrics if enabled
                reward = 0.0
                if enable_ground_truth:
                    # Support both key names for backward compatibility
                    reference_image_path = (
                        self.current_task_payload.get("reference_image")
                        or self.current_task_payload.get("reference_image_path")
                    )
                    if not reference_image_path:
                        raise RuntimeError(
                            "Design2Code evaluation requires reference_image in task payload. "
                            f"Available keys: {list(self.current_task_payload.keys())}"
                        )

                    # Resolve relative paths against task directory
                    ref_path = Path(reference_image_path)
                    if not ref_path.is_absolute():
                        task_dir = self.current_task_payload.get("_task_dir")
                        if task_dir:
                            reference_image_path = str(Path(task_dir) / reference_image_path)

                    from w8_rl.rewards.ground_truth import compute_ground_truth_from_paths
                    gt_metrics = compute_ground_truth_from_paths(
                        reference_path=str(reference_image_path),
                        generated_path=signals["screenshot_path"],
                        include_clip=True,
                        include_text=True,
                    )
                    # GroundTruthMetrics is a dataclass, not a dict. Store a dict
                    # for downstream JSON consumers and read the combined score
                    # via its attribute to avoid AttributeError at runtime.
                    signals["ground_truth"] = gt_metrics.to_dict()
                    reward = gt_metrics.combined

                return reward, signals
        except Exception as e:
            logger.error(f"Design2Code evaluation failed: {e}", exc_info=True)
            return 0.0, {"error": str(e)}

    async def _evaluate_swebench(self, patch_content: str) -> tuple[float, dict[str, Any]]:
        """
        Evaluate SWE-bench patch submission.

        For SWE-bench tasks, we evaluate using multiple signals:
        1. Patch format validity (is it a valid git diff?)
        2. Patch similarity to gold patch (if available)
        3. Rubric-based partial credit (if rubric is available)

        Full test execution is expensive and requires Docker.
        For Tinker training, we use execution-free signals.

        Args:
            patch_content: The submitted diff patch

        Returns:
            Tuple of (reward, signals_dict)
        """
        signals: dict[str, Any] = {}

        if not patch_content:
            logger.warning("Empty patch content submitted for SWE-bench evaluation")
            return 0.0, {"error": "empty_patch"}

        # Get task metadata
        gold_patch = self.current_task_payload.get("patch", "")
        test_patch = self.current_task_payload.get("test_patch", "")
        test_cmd = self.current_task_payload.get("test_cmd", "")
        fail_to_pass = self.current_task_payload.get("fail_to_pass", [])
        pass_to_pass = self.current_task_payload.get("pass_to_pass", [])

        signals["patch_length"] = len(patch_content)
        signals["has_test_patch"] = bool(test_patch)
        signals["has_gold_patch"] = bool(gold_patch)
        signals["test_cmd"] = test_cmd

        # Check if patch looks like a valid git diff
        is_valid_diff = (
            "diff --git" in patch_content
            or patch_content.strip().startswith("---")
            or "@@" in patch_content
        )
        signals["is_valid_diff"] = is_valid_diff

        if not is_valid_diff:
            logger.warning(
                f"Patch does not appear to be a valid diff: {patch_content[:100]}..."
            )
            return 0.0, {**signals, "error": "invalid_diff_format"}

        reward = 0.0

        # Compute patch similarity if gold patch is available
        if gold_patch:
            try:
                from w8_rl.rewards.patch_similarity import compute_patch_similarity

                result = compute_patch_similarity(gold_patch, patch_content)
                similarity = result.similarity
                signals["patch_similarity"] = similarity
                signals["gold_files"] = result.gold_files
                signals["agent_files"] = result.agent_files

                # Use similarity as reward (0.0 to 1.0)
                reward = similarity

                logger.info(
                    f"SWE-bench patch similarity: {similarity:.4f}, "
                    f"gold_files={result.gold_files}, agent_files={result.agent_files}"
                )

            except Exception as e:
                logger.warning(f"Patch similarity computation failed: {e}")
                signals["patch_similarity_error"] = str(e)

        # TODO: Add rubric-based partial credit evaluation
        # This requires LLM call which may not be available in all contexts
        # fact_groups = self.current_task_payload.get("fact_groups", [])
        # if fact_groups:
        #     rubric_reward = await self._evaluate_rubric(patch_content, fact_groups)
        #     reward = max(reward, rubric_reward)

        logger.info(
            f"SWE-bench evaluation: reward={reward:.4f}, "
            f"is_valid_diff={is_valid_diff}, "
            f"patch_length={len(patch_content)}"
        )

        return reward, signals

    # =========================================================================
    # Fault Injection (for testing)
    # =========================================================================

    def inject_action_delay(self, delay_s: float) -> None:
        """
        Inject artificial delay before action execution.

        Used for testing async behavior - proves slow envs don't block fast envs.

        Args:
            delay_s: Delay in seconds (0 to disable)
        """
        self._injected_action_delay_s = delay_s
        logger.info(f"Env {self.env_id} injected action delay: {delay_s}s")

    def inject_cdp_disconnect(self) -> None:
        """
        Simulate CDP disconnect for testing recovery.

        Triggers the CDP disconnect handler as if the connection was lost.
        """
        logger.info(f"Env {self.env_id} injecting CDP disconnect")
        asyncio.create_task(self._handle_cdp_disconnect())


@ray.remote(num_cpus=0.5, max_restarts=3, max_task_retries=2, max_concurrency=10)
class EnvActor(EnvActorBase):
    """
    Ray Actor wrapper for EnvActorBase.

    Ray Configuration:
    - num_cpus=0.5: Allow 2 actors per CPU core
    - max_restarts=3: Auto-restart on actor failures
    - max_task_retries=2: Retry failed method calls

    Use EnvActorBase directly for testing without Ray.
    """
    pass
