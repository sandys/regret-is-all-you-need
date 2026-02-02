"""
Tinker environment adapter for W8-RL.

Wraps EnvActor directly (like SkyRL and OpenEnv do) to implement Tinker's
async Env interface for token-based RL training.
"""

import logging
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

from w8_rl.tinker.types import Action, Metrics, StepResult, StopCondition
from w8_rl.tinker.renderer import W8RLRenderer
from w8_rl.tinker.ray_utils import await_ray, DEFAULT_RAY_TIMEOUT_S

if TYPE_CHECKING:
    import ray

logger = logging.getLogger(__name__)


class TinkerEnvAdapter:
    """
    Tinker Env adapter that wraps EnvActor directly.

    Parallel to:
    - SkyRL's RayBackedTextEnv (wraps EnvActor → BaseTextEnv)
    - OpenEnv's OpenEnvDeployment (wraps EnvActor → HTTP API)

    This adapter implements Tinker's async Env interface:
    - initial_observation() → tokenized prompt
    - step(tokens) → reward, done, next_obs
    - close() → cleanup

    Key design decisions:
    1. Wraps EnvActor DIRECTLY (not through SkyRL layer)
    2. Uses await_ray() helper for all Ray calls (timeout enforcement)
    3. Single-use: one episode per adapter instance (no pooling)
    4. Action format: <action>{"type":"submit","content":"..."}</action>
    """

    def __init__(
        self,
        task_id: str,
        task_payload: Dict[str, Any],
        renderer: W8RLRenderer,
        env_actor: Optional["ray.actor.ActorHandle"] = None,
        max_tokens: int = 2048,
        timeout_s: float = DEFAULT_RAY_TIMEOUT_S,
    ):
        """
        Initialize the adapter.

        Args:
            task_id: Task identifier (e.g., "design2code_0000")
            task_payload: Task configuration dict
            renderer: W8RLRenderer for ObsRef ↔ token conversion
            env_actor: Ray actor handle for EnvActor (created if None)
            max_tokens: Max tokens for action generation
            timeout_s: Timeout for Ray calls
        """
        self._task_id = task_id
        self._task_payload = task_payload
        self._renderer = renderer
        self._env_actor = env_actor
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s

        # Episode state
        self._epoch = 0
        self._step_id = 0
        self._initialized = False
        self._closed = False

        # Metrics tracking
        self._total_reward = 0.0
        self._step_count = 0

        # Last observation reference (for visual reasoning fallback)
        self._last_obs_ref: Optional[Any] = None

    @property
    def last_obs_ref(self) -> Optional[Any]:
        """Get the last ObsRef received from the environment."""
        return self._last_obs_ref

    @property
    def task_id(self) -> str:
        """Get task ID."""
        return self._task_id

    @property
    def is_initialized(self) -> bool:
        """Check if episode has been initialized."""
        return self._initialized

    @property
    def is_closed(self) -> bool:
        """Check if adapter has been closed."""
        return self._closed

    async def initial_observation(self) -> Tuple[Any, StopCondition]:
        """
        Initialize episode via EnvActor.reset_external().

        Returns:
            Tuple of (observation, stop_condition)
            - observation: Tokenized prompt (tinker.ModelInput or dict)
            - stop_condition: Generation stop condition
        """
        if self._initialized:
            raise RuntimeError(
                f"TinkerEnvAdapter {self._task_id} already initialized"
            )
        if self._closed:
            raise RuntimeError(
                f"TinkerEnvAdapter {self._task_id} has been closed"
            )
        if self._env_actor is None:
            raise RuntimeError(
                f"TinkerEnvAdapter {self._task_id} has no EnvActor"
            )

        task_type = self._task_payload.get("task_type", "unknown")
        logger.info(f"TinkerEnvAdapter {self._task_id}: initializing, task_type={task_type}")

        # Call EnvActor via await_ray helper (avoids event-loop issues)
        obs_ref, epoch, step_id = await await_ray(
            self._env_actor.reset_external.remote(self._task_payload),
            timeout_s=self._timeout_s,
        )

        self._epoch = epoch
        self._step_id = step_id
        self._initialized = True
        self._last_obs_ref = obs_ref

        logger.debug(
            f"TinkerEnvAdapter {self._task_id}: reset complete, "
            f"epoch={epoch}, step_id={step_id}"
        )

        # Convert ObsRef → tokenized Observation
        obs = self._renderer.obsref_to_observation(obs_ref, self._task_payload)

        # Create stop condition
        stop = StopCondition(
            max_tokens=self._max_tokens,
            stop_sequences=["</action>"],
            include_stop_sequence=True,
        )

        return obs, stop

    async def step(self, action: Action) -> StepResult:
        """
        Execute token sequence via EnvActor.step_external().

        Args:
            action: Token IDs from sampler

        Returns:
            StepResult with reward, done, next observation, etc.
        """
        if not self._initialized:
            raise RuntimeError(
                f"TinkerEnvAdapter {self._task_id} not initialized"
            )
        if self._closed:
            raise RuntimeError(
                f"TinkerEnvAdapter {self._task_id} has been closed"
            )
        if self._env_actor is None:
            raise RuntimeError(
                f"TinkerEnvAdapter {self._task_id} has no EnvActor"
            )

        # Decode tokens → action string (MUST emit valid action format)
        action_text = self._renderer.tokens_to_action(action)

        logger.debug(
            f"TinkerEnvAdapter {self._task_id}: step {self._step_id}, "
            f"action_preview={action_text[:100]}..."
        )

        # Call EnvActor via await_ray helper
        # Handle epoch mismatch (actor restart) by re-initializing
        try:
            obs_ref, reward, done, info = await await_ray(
                self._env_actor.step_external.remote(
                    action=action_text,
                    epoch=self._epoch,
                    step_id=self._step_id,
                ),
                timeout_s=self._timeout_s,
            )
        except ValueError as e:
            if "Epoch mismatch" in str(e) or "Step ID mismatch" in str(e):
                # Actor was restarted by Ray (max_restarts=3), re-initialize
                logger.warning(
                    f"TinkerEnvAdapter {self._task_id}: epoch/step mismatch, "
                    f"actor may have restarted. Re-initializing..."
                )

                # Re-initialize the actor with reset_external
                self._initialized = False
                obs_ref, epoch, step_id = await await_ray(
                    self._env_actor.reset_external.remote(self._task_payload),
                    timeout_s=self._timeout_s,
                )
                self._epoch = epoch
                self._step_id = step_id
                self._initialized = True

                # Retry the step with new epoch/step_id
                obs_ref, reward, done, info = await await_ray(
                    self._env_actor.step_external.remote(
                        action=action_text,
                        epoch=self._epoch,
                        step_id=self._step_id,
                    ),
                    timeout_s=self._timeout_s,
                )
            else:
                raise

        # Update state
        self._step_id += 1
        self._step_count += 1
        self._total_reward += reward
        self._last_obs_ref = obs_ref

        logger.debug(
            f"TinkerEnvAdapter {self._task_id}: step result, "
            f"reward={reward}, done={done}"
        )

        # Convert ObsRef → tokenized Observation
        next_obs = self._renderer.obsref_to_observation(obs_ref, self._task_payload)

        # Extract metrics from info
        metrics = self._extract_metrics(info)

        return StepResult(
            reward=reward,
            episode_done=done,
            next_observation=next_obs,
            next_stop_condition=StopCondition(
                max_tokens=self._max_tokens,
                stop_sequences=["</action>"],
                include_stop_sequence=True,
            ),
            metrics=metrics,
            logs={
                "action_preview": action_text[:100],
                "chromiumrl_signals": info.get("signals", {}),
                "reward_breakdown": info.get("reward_breakdown", {}),
            },
        )

    async def close(self) -> None:
        """
        Cleanup via EnvActor.close_external().

        Releases EnvActor resources. After close(), the adapter cannot be reused.
        """
        if self._closed:
            return

        self._closed = True

        logger.info(
            f"TinkerEnvAdapter {self._task_id}: closing, "
            f"steps={self._step_count}, total_reward={self._total_reward}"
        )

        if self._env_actor is not None:
            try:
                await await_ray(
                    self._env_actor.close_external.remote(),
                    timeout_s=self._timeout_s,
                )
            except Exception as e:
                logger.warning(
                    f"TinkerEnvAdapter {self._task_id}: close_external failed: {e}"
                )

    def _extract_metrics(self, info: Dict[str, Any]) -> Metrics:
        """
        Extract metrics from step info dict.

        Args:
            info: Info dict from step_external()

        Returns:
            Metrics dict for Tinker
        """
        metrics: Metrics = {}

        # Extract reward breakdown if present
        reward_breakdown = info.get("reward_breakdown", {})
        for key, value in reward_breakdown.items():
            if isinstance(value, (int, float)):
                metrics[f"reward_{key}"] = value

        # Extract signals
        signals = info.get("signals", {})
        for key, value in signals.items():
            if isinstance(value, (int, float)) and not key.startswith("_"):
                metrics[f"signal_{key}"] = value

        # Add step timing
        step_time_ms = info.get("step_time_ms")
        if step_time_ms is not None:
            metrics["step_time_ms"] = step_time_ms

        return metrics

    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of episode execution.

        Returns:
            Dict with task_id, steps, total_reward, etc.
        """
        return {
            "task_id": self._task_id,
            "epoch": self._epoch,
            "steps": self._step_count,
            "total_reward": self._total_reward,
            "initialized": self._initialized,
            "closed": self._closed,
        }
