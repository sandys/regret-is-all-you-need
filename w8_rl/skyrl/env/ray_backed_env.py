"""
RayBackedTextEnv - SkyRL BaseTextEnv implementation using Ray actors.

Direct Ray proxy to EnvActor for external-policy rollouts.

Per CODEX-RAY-SERVE.md:
- Implements BaseTextEnv interface
- Routes to EnvActor via Ray actor handle
- Wires in task scheduling, horizon policy, early stop
- Converts ObsRef to ConversationType
- Starts task containers via TaskExecutor before reset
"""

import asyncio
import concurrent.futures
import json
import logging
import re
import os
import time
import threading
import urllib.request
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import ray

from w8_rl.rollout.config import RolloutConfig
from w8_rl.rollout.messages import ObsRef
from w8_rl.skyrl.env.base_text_env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    ConversationType,
)
from w8_rl.skyrl.env.obsref_adapter import (
    obsref_to_conversation,
    obsref_to_assistant_response,
    create_system_prompt,
)

if TYPE_CHECKING:
    from w8_rl.rollout.env_actor import EnvActorBase

logger = logging.getLogger(__name__)

# Environment variable to enable pre-started container mode (default OFF)
PRE_STARTED_CONTAINER_MODE = os.environ.get("W8RL_PRE_STARTED_CONTAINERS", "").lower() in ("1", "true", "yes")


class RayBackedTextEnv(BaseTextEnv):
    """
    SkyRL BaseTextEnv implementation backed by Ray EnvActor.

    Provides synchronous step/init interface that routes to EnvActor
    via Ray's async-to-sync bridge.

    Integrates:
    - Task scheduling (from w8_rl/rollout/schedulers/)
    - Horizon policy (from w8_rl/rollout/horizon.py)
    - Early stop (from w8_rl/rollout/early_stop.py)
    """

    def __init__(
        self,
        config: Optional[RolloutConfig] = None,
        env_actor: Optional["ray.actor.ActorHandle"] = None,
        docker_network: str = "griddly-ray-w8-rl",
    ):
        """
        Initialize RayBackedTextEnv.

        Args:
            config: RolloutConfig for creating EnvActor if not provided
            env_actor: Optional existing EnvActor handle
            docker_network: Docker network for task containers
        """
        super().__init__()

        self.config = config or RolloutConfig()
        # Prefer container-provided CDP_URL/ADB_HOST if present
        env_cdp = os.environ.get("CDP_URL") or os.environ.get("W8RL_CDP_URL")
        if env_cdp:
            self.config.cdp_url = env_cdp

        env_adb = os.environ.get("ADB_HOST") or os.environ.get("W8RL_ADB_HOST")
        if env_adb:
            self.config.adb_host = env_adb
        else:
            android_container = os.environ.get("ANDROID_CONTAINER")
            if android_container and self.config.adb_host == "android-sidecar-0:5555":
                self.config.adb_host = f"container:{android_container}"
            elif env_cdp and self.config.adb_host == "android-sidecar-0:5555":
                try:
                    from urllib.parse import urlparse
                    host = urlparse(env_cdp).hostname or "localhost"
                    self.config.adb_host = f"{host}:5555"
                except Exception:
                    pass
        self._env_actor = env_actor
        self._env_id = 0
        self._docker_network = docker_network

        # Episode state
        self._epoch = 0
        self._step_id = 0
        self._task_id: Optional[str] = None
        self._task_description: Optional[str] = None
        self._task_type: Optional[str] = None

        # Conversation history
        self._conversation: ConversationType = []

        # Last observation for reference
        self._last_obs_ref: Optional[ObsRef] = None

        # Scheduler integration (lazy load)
        self._scheduler = None

        # Horizon and early stop (from EnvActor config)
        self.max_turns = self.config.max_steps

        # Task container reference (for cleanup)
        self._task_container = None
        self._serve_url: Optional[str] = None
        self._serve_port: int = 3000
        self._task_spec = None
        self._ensure_lock = threading.Lock()
        self._step_timeout_s = float(os.getenv("W8RL_SKYRL_STEP_TIMEOUT_S", "60"))
        self._serve_url_timeout_s = float(os.getenv("W8RL_SERVE_URL_TIMEOUT_S", "30"))
        self._serve_url_poll_s = float(os.getenv("W8RL_SERVE_URL_POLL_S", "1"))
        self._sync_executor: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ray_backed_env",
            )
        )

    def init(
        self,
        prompt: ConversationType,
    ) -> Tuple[ConversationType, Dict[str, Any]]:
        """
        Initialize environment for new episode.

        Per SkyRL spec: Accepts ConversationType (not str).
        Per CODEX-RAY-SERVE.md: Starts task container before reset.

        Args:
            prompt: Initial conversation with task info

        Returns:
            Tuple of (initial_conversation, metadata)
        """
        # Extract task info from prompt
        task_info = self._extract_task_info(prompt)
        self._task_id = task_info.get("task_id", f"skyrl_{self._env_id}")
        self._task_description = task_info.get("description")
        self._task_type = task_info.get("task_type")

        # Load task spec for metadata (reference images, etc.)
        from w8_rl.tasks.executor import TaskExecutor
        from w8_rl.tasks.spec import TaskValidationError

        executor = TaskExecutor(network=self._docker_network)
        try:
            self._task_spec = executor.load_task(self._task_id)
            self._task_type = self._task_spec.task_type or self._task_type
        except TaskValidationError as e:
            logger.warning(f"Task spec not found for {self._task_id}: {e}")
            self._task_spec = None

        # Start task container (Gap 3+4: before reset_external)
        # Unless pre-started mode is enabled
        if PRE_STARTED_CONTAINER_MODE:
            # Pre-started mode: require serve_url in task_info
            self._serve_url = task_info.get("serve_url")
            self._serve_port = int(task_info.get("serve_port", 3000))
            if not self._serve_url:
                raise ValueError(
                    "Pre-started container mode requires serve_url in task payload. "
                    "Set W8RL_PRE_STARTED_CONTAINERS=false or provide serve_url."
                )
            logger.info(f"Using pre-started container at {self._serve_url}")
            self._wait_for_serve_url(self._serve_url)
        else:
            # Normal mode: start task container via TaskExecutor
            self._serve_url, self._serve_port = self._start_task_container(
                executor=executor,
                task_id=self._task_id,
            )

        # Build task payload with explicit serve_url
        task_payload = {
            "task_id": self._task_id,
            "max_steps": self.max_turns,
            "serve_url": self._serve_url,
            "serve_port": self._serve_port,
            "docker_network": self._docker_network,
        }
        if self._task_spec is not None:
            if self._task_spec.reference_image:
                task_payload["reference_image"] = str(self._task_spec.reference_image)
            if self._task_spec.reference_html_path:
                task_payload["reference_html"] = str(self._task_spec.reference_html_path)
            task_payload["task_type"] = self._task_spec.task_type
        task_payload.update(task_info)

        # Ensure EnvActor exists
        self._ensure_actor()

        # Reset environment via Ray
        obs_ref, epoch, step_id = self._run_sync(
            self._env_actor.reset_external.remote(task_payload)
        )

        # Update state
        self._epoch = epoch
        self._step_id = step_id
        self.turns = 0
        self._last_obs_ref = obs_ref

        # Build initial conversation
        self._conversation = []

        # System prompt
        system_msg = create_system_prompt(
            task_id=self._task_id,
            task_description=self._task_description,
            max_steps=self.max_turns,
            task_type=self._task_type,
        )
        self._conversation.append(system_msg)

        # Initial observation
        obs_messages = obsref_to_conversation(
            obs_ref,
            task_description=self._task_description,
            include_screenshot=True,
        )
        self._conversation.extend(obs_messages)

        # Metadata
        metadata = {
            "task_id": self._task_id,
            "epoch": self._epoch,
            "step_id": self._step_id,
            "url": obs_ref.url,
            "signals": obs_ref.signals,
        }

        logger.info(f"RayBackedTextEnv init: task={self._task_id}, epoch={self._epoch}")

        return self._conversation.copy(), metadata

    def step(self, action: str) -> BaseTextEnvStepOutput:
        """
        Execute action in environment.

        Applies horizon and early-stop policies (Gap 6).

        Args:
            action: LLM output containing action

        Returns:
            BaseTextEnvStepOutput with observations, reward, done
        """
        if not self._env_actor:
            raise RuntimeError("Environment not initialized. Call init() first.")

        # Check horizon (Gap 6: Rollout algorithms)
        if self.turns >= self.max_turns:
            logger.info(f"Horizon reached: {self.turns} >= {self.max_turns}")
            if self._is_design2code_task():
                raise RuntimeError(
                    "Design2Code episode ended without submit "
                    "(reason=horizon)"
                )
            return {
                "observations": self._conversation.copy(),
                "reward": 0.0,
                "done": True,
                "metadata": {"termination_reason": "horizon", "turn": self.turns},
            }

        # Execute action via Ray
        try:
            normalized_action = self._normalize_action_for_task(action)
            obs_ref, reward, done, info = self._run_sync(
                self._env_actor.step_external.remote(
                    action=normalized_action,
                    epoch=self._epoch,
                    step_id=self._step_id,
                )
            )
        except ValueError as e:
            logger.error(f"Invalid action: {e}")
            return {
                "observations": self._conversation.copy(),
                "reward": 0.0,
                "done": True,
                "metadata": {"error": str(e), "termination_reason": "invalid_action"},
            }
        except Exception as e:
            logger.exception(f"Step failed: {e}")
            raise

        # Update state
        self._step_id += 1
        self.turns += 1
        self._last_obs_ref = obs_ref

        # Add assistant action to conversation
        action_msg = {
            "role": "assistant",
            "content": normalized_action,
        }
        self._conversation.append(action_msg)

        # Add observation response
        obs_messages = obsref_to_assistant_response(
            obs_ref,
            action_taken=action[:100],  # Truncate for display
            reward=reward,
            done=done,
        )
        self._conversation.extend(obs_messages)

        # Check early stop signals (Gap 6: Rollout algorithms)
        signals = obs_ref.signals or {}
        if not done and self._should_early_stop(signals):
            done = True
            info["termination_reason"] = "early_stop"
            logger.info(f"Early stop triggered at turn {self.turns}")
            if self._is_design2code_task():
                raise RuntimeError(
                    "Design2Code episode ended without submit "
                    "(reason=early_stop)"
                )

        # Build metadata
        metadata: Dict[str, Any] = {
            "turn": self.turns,
            "epoch": self._epoch,
            "step_id": self._step_id,
            "url": obs_ref.url,
            "signals": signals,
        }
        metadata.update(info)

        # Parse action for postprocessing
        postprocessed = self._postprocess_action(action)

        output: BaseTextEnvStepOutput = {
            "observations": self._conversation.copy(),
            "reward": reward,
            "done": done,
            "metadata": metadata,
            "postprocessed_action": postprocessed,
        }

        logger.debug(
            f"RayBackedTextEnv step: turn={self.turns}, reward={reward:.4f}, done={done}"
        )

        return output

    def _is_design2code_task(self) -> bool:
        return (
            self._task_type == "design2code"
            or (self._task_id or "").startswith("design2code_")
        )

    def close(self):
        """Clean up environment resources."""
        if self._env_actor:
            try:
                self._run_sync(self._env_actor.close_external.remote())
            except Exception as e:
                logger.warning(f"Error closing environment: {e}")

        # Stop task container if not in pre-started mode
        if not PRE_STARTED_CONTAINER_MODE:
            self._stop_task_container()

        if self._sync_executor is not None:
            self._sync_executor.shutdown(wait=True)
            self._sync_executor = None

        self._env_actor = None
        self._conversation = []
        self._serve_url = None
        logger.info("RayBackedTextEnv closed")

    def get_metrics(self) -> Dict[str, Any]:
        """Get episode metrics."""
        metrics = super().get_metrics()
        metrics.update({
            "task_id": self._task_id,
            "epoch": self._epoch,
            "final_step_id": self._step_id,
        })

        if self._last_obs_ref:
            metrics["final_url"] = self._last_obs_ref.url
            metrics["final_signals"] = self._last_obs_ref.signals

        return metrics

    def _run_sync(self, obj):
        """
        Safe async-to-sync bridge for Ray ObjectRefs and coroutines.

        - If passed a Ray ObjectRef, wait/get with timeout.
        - If passed a coroutine, run it safely (thread pool if loop is running).
        """
        # Ray ObjectRef path
        if isinstance(obj, ray.ObjectRef):
            ready, _ = ray.wait([obj], timeout=self._step_timeout_s)
            if not ready:
                raise TimeoutError(
                    f"Ray ObjectRef timed out after {self._step_timeout_s}s"
                )
            return ray.get(ready[0])

        # Coroutine path
        if asyncio.iscoroutine(obj):
            try:
                asyncio.get_running_loop()
                if self._sync_executor is None:
                    self._sync_executor = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="ray_backed_env",
                    )
                future = self._sync_executor.submit(asyncio.run, obj)
                return future.result(timeout=self._step_timeout_s)
            except RuntimeError:
                return asyncio.run(obj)

        raise TypeError(f"_run_sync expected ObjectRef or coroutine, got {type(obj)}")

    def _start_task_container(
        self,
        executor,
        task_id: str,
    ) -> Tuple[str, int]:
        """
        Start task container via TaskExecutor.

        Per CODEX-RAY-SERVE.md: External-policy paths must start the task
        container before reset_external.

        Args:
            task_id: Task identifier

        Returns:
            Tuple of (serve_url, serve_port)

        Raises:
            Exception: If container startup fails
        """
        logger.info(f"Starting task container for {task_id}")

        try:
            from w8_rl.tasks.spec import TaskValidationError
            spec = executor.load_task(task_id)
            self._task_spec = spec

            # Build image if needed (may take a while first time)
            if not executor.image_exists(spec):
                logger.info(f"Building image for {task_id}...")
                executor.build_image(spec)

            # Start container
            container = executor.start_container(spec)
            self._task_container = container

            # Extract IP from container
            # Pattern from reward_collector.py:1069-1079
            container.reload()
            networks = container.attrs.get("NetworkSettings", {}).get("Networks", {})
            ip = networks.get(self._docker_network, {}).get("IPAddress", "")

            # Fallback: try any network
            if not ip:
                for net in networks.values():
                    ip = net.get("IPAddress")
                    if ip:
                        break

            if not ip:
                # Use container name as hostname (Docker DNS)
                container_name = f"task-{task_id.replace('/', '-').replace('__', '-').lower()}"
                ip = container_name

            serve_port = spec.serve_port or 3000
            serve_url = f"http://{ip}:{serve_port}"

            self._serve_url = serve_url
            self._serve_port = serve_port
            self._wait_for_serve_url(serve_url)

            logger.info(f"Task container started: {serve_url}")
            return serve_url, serve_port

        except TaskValidationError as e:
            logger.error(f"Task validation failed: {e}")
            raise
        except Exception as e:
            logger.error(f"Failed to start task container for {task_id}: {e}")
            raise

    def _stop_task_container(self):
        """Stop and remove task container if running."""
        if self._task_container:
            try:
                self._task_container.stop(timeout=10)
                self._task_container.remove(force=True)
                logger.info(f"Stopped task container for {self._task_id}")
            except Exception as e:
                logger.warning(f"Error stopping task container: {e}")
            finally:
                self._task_container = None

    def _ensure_actor(self):
        """Ensure EnvActor exists, creating if needed."""
        with self._ensure_lock:
            if self._env_actor is not None:
                return

            # Connect to Ray
            if not ray.is_initialized():
                ray_address = os.getenv("RAY_ADDRESS")
                try:
                    if ray_address:
                        ray.init(address=ray_address, ignore_reinit_error=True)
                        logger.info(f"Connected to Ray at {ray_address}")
                    else:
                        ray.init(address="auto")
                        logger.info("Connected to Ray via address='auto'")
                except Exception as e:
                    raise RuntimeError(f"Failed to initialize Ray: {e}") from e

            # Create new EnvActor
            from w8_rl.rollout.env_actor import EnvActor

            self._env_actor = EnvActor.remote(
                env_id=self._env_id,
                config=self.config,
            )

            # Boot the actor
            self._run_sync(self._env_actor.boot.remote())

            logger.info(f"Created and booted EnvActor {self._env_id}")

    def _wait_for_serve_url(self, serve_url: str) -> None:
        """Wait until task serve_url responds or timeout."""
        deadline = time.monotonic() + self._serve_url_timeout_s
        last_error: Optional[Exception] = None

        while time.monotonic() < deadline:
            try:
                req = urllib.request.Request(serve_url, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if 200 <= resp.status < 300:
                        return
            except Exception as e:
                last_error = e
            time.sleep(self._serve_url_poll_s)

        raise TimeoutError(
            f"serve_url did not respond within {self._serve_url_timeout_s}s: "
            f"{serve_url} ({last_error})"
        )

    def _extract_task_info(self, prompt: ConversationType) -> Dict[str, Any]:
        """Extract task information from prompt conversation."""
        info: Dict[str, Any] = {}

        for msg in prompt:
            content = msg.get("content", "")

            # Look for task_id patterns
            if "task:" in content.lower() or "task_id:" in content.lower():
                for line in content.split("\n"):
                    line_lower = line.lower()
                    if "task:" in line_lower or "task_id:" in line_lower:
                        # Extract value after colon
                        parts = line.split(":", 1)
                        if len(parts) > 1:
                            value = parts[1].strip()
                            if not info.get("task_id"):
                                info["task_id"] = value

            # Use first user message as description
            if msg.get("role") == "user" and not info.get("description"):
                info["description"] = content[:500]  # Truncate

        return info

    def _normalize_action_for_task(self, action: str) -> str:
        """
        Normalize policy output into a valid action string for EnvActor.

        For Design2Code, if the policy returns raw HTML or markdown fenced HTML,
        wrap it in a submit action:
        <action>{"type":"submit","content":"<html>...</html>"}</action>
        """
        if not action:
            return action

        is_design2code = (
            self._task_type == "design2code"
            or (self._task_id or "").startswith("design2code_")
        )
        if not is_design2code:
            return action

        stripped = action.strip()

        # If already in <action ...> format, leave as-is
        if stripped.lower().startswith("<action"):
            return action

        html = stripped
        # Extract from ```html fences if present
        if "```" in stripped:
            fence_match = re.search(r"```html\s*(.*?)```", stripped, re.DOTALL | re.IGNORECASE)
            if fence_match:
                html = fence_match.group(1).strip()

        # Heuristic: only wrap if it looks like HTML
        if "<html" in html.lower() or "<!doctype" in html.lower():
            payload = {"type": "submit", "content": html}
            return f"<action>{json.dumps(payload)}</action>"

        return action

    def _should_early_stop(self, signals: Dict[str, Any]) -> bool:
        """
        Check if early termination should occur based on signals.

        Gap 6: Integrates early stop policy from w8_rl/rollout/early_stop.py

        Args:
            signals: ChromiumRL signals from observation

        Returns:
            True if episode should terminate early
        """
        # Check for explicit failure signals
        if signals.get("task_failed"):
            return True

        # Check for unrecoverable errors
        if signals.get("cdp_disconnected"):
            return True

        # Check DOM progress stagnation (DomProgressStopPolicy)
        # If DOM hasn't changed for patience steps, stop early
        # This is checked by EnvActor, but we can double-check here
        if signals.get("dom_stagnant"):
            return True

        return False

    def _postprocess_action(self, action: str) -> Optional[str]:
        """Extract and normalize action from LLM output."""
        import re

        action = action.strip()

        # Look for <action>JSON</action> tag first
        json_tag_match = re.search(r'<action[^>]*>(.*?)</action>', action, re.DOTALL | re.IGNORECASE)
        if json_tag_match:
            return json_tag_match.group(0)

        # Look for <action .../> tag
        match = re.search(r'<action\s+([^>]+)/?\s*>', action, re.IGNORECASE)
        if match:
            return f"<action {match.group(1)}/>"

        # Look for JSON action
        json_match = re.search(r'\{[^}]*"type"[^}]*\}', action)
        if json_match:
            return json_match.group(0)

        # Simple keywords
        action_lower = action.lower()
        for keyword in ("finish", "abort", "noop", "done", "submit"):
            if keyword in action_lower:
                return keyword

        return None


def create_env_from_task(
    task_id: str,
    task_payload: Optional[Dict[str, Any]] = None,
    config: Optional[RolloutConfig] = None,
) -> RayBackedTextEnv:
    """
    Create RayBackedTextEnv for a specific task.

    Convenience function for direct task-based initialization.

    Args:
        task_id: Task identifier
        task_payload: Optional task configuration
        config: Optional RolloutConfig

    Returns:
        Initialized RayBackedTextEnv
    """
    env = RayBackedTextEnv(config=config)

    # Build initial prompt
    payload = task_payload or {}
    description = payload.get("problem_statement", f"Complete task: {task_id}")

    prompt: ConversationType = [
        {
            "role": "user",
            "content": f"Task: {task_id}\n\n{description}",
        }
    ]

    # Initialize
    env.init(prompt)

    return env
