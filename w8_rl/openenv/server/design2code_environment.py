"""
W8-RL OpenEnv Design2Code Environment.

Server-side environment that evaluates generated HTML for Design2Code tasks.
"""

import logging
import uuid
from typing import Any, Dict, Optional

from w8_rl.env.design2code_env import Design2CodeEnv
from w8_rl.openenv.models import W8RLAction, W8RLObservation, W8RLState, W8RLStepResult
from w8_rl.utils.async_runner import AsyncRunner

# Import OpenEnv base Environment for subclassing
try:
    from openenv_core import Environment
    _OPENENV_ENV_AVAILABLE = True
except ImportError:
    Environment = object
    _OPENENV_ENV_AVAILABLE = False

logger = logging.getLogger(__name__)


class W8RLD2CEnvironment(Environment):
    """OpenEnv-compatible Design2Code environment."""

    def __init__(
        self,
        cdp_url: str = "http://localhost:9224",
        docker_network: str = "griddly-ray-w8-rl",
        max_turns: int = 1,
        android_container: str = "griddly-android-world",
        run_official_eval: bool = False,
    ):
        self.cdp_url = cdp_url
        self.docker_network = docker_network
        self.max_turns = max_turns
        self.android_container = android_container
        self.run_official_eval = run_official_eval

        self._episode_id: Optional[str] = None
        self._instance_id: Optional[str] = None
        self._step_count: int = 0
        self._done: bool = False

        self._env: Optional[Design2CodeEnv] = None
        self._runner = AsyncRunner()

    def _run_async(self, coro):
        return self._runner.run(coro)

    def _ensure_env(self):
        if self._env is None:
            self._env = Design2CodeEnv(
                cdp_url=self.cdp_url,
                docker_network=self.docker_network,
                android_container=self.android_container,
            )

    def reset(
        self,
        instance_id: Optional[str] = None,
        problem_statement: Optional[str] = None,
    ) -> W8RLObservation:
        if instance_id is None:
            raise ValueError("instance_id is required for reset")
        self._ensure_env()

        result = self._run_async(self._env.reset(instance_id, problem_statement=problem_statement))

        self._episode_id = str(uuid.uuid4())
        self._instance_id = instance_id
        self._step_count = 0
        self._done = False

        return W8RLObservation(
            content=result["prompt"],
            metadata=result["metadata"],
        )

    def step(self, action: W8RLAction) -> W8RLStepResult:
        if self._env is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        if self._done:
            raise RuntimeError("Episode already done. Call reset() to start a new episode.")

        self._step_count += 1
        if self._step_count > self.max_turns:
            self._done = True
            return W8RLStepResult(
                observation=W8RLObservation(
                    content="Max turns exceeded.",
                    metadata={"step_count": self._step_count},
                ),
                reward=0.0,
                done=True,
            )

        if action.type not in {"submit", "design2code"}:
            raise ValueError(f"Unsupported action type for Design2Code: {action.type}")

        html = action.content or action.metadata.get("html")
        if not html:
            raise ValueError("Design2Code requires HTML in action.content or action.metadata['html']")

        reward, info, done = self._run_async(
            self._env.step(generated_html=html, run_official_eval=self.run_official_eval)
        )
        self._done = done

        return W8RLStepResult(
            observation=W8RLObservation(
                content="Design2Code evaluation complete.",
                metadata=info,
            ),
            reward=reward if done else 0.0,
            done=done,
        )

    def state(self) -> W8RLState:
        if self._episode_id is None or self._instance_id is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return W8RLState(
            episode_id=self._episode_id,
            step_count=self._step_count,
            instance_id=self._instance_id,
        )

    def close(self) -> None:
        if self._env is not None:
            try:
                self._runner.run(self._env.aclose())
            except Exception as exc:
                logger.warning(f"Design2CodeEnv async close failed: {exc}")
            self._env.close()
            self._env = None
        self._runner.close()
