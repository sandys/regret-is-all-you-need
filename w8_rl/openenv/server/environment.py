"""
W8-RL OpenEnv Environment.

Server-side environment implementation that runs inside Docker.

Per OpenEnv spec:
- MUST subclass Environment base class from openenv-core
- Provides reset(), step(), state(), close() methods
- state() is a method (not property)
"""

import logging
import uuid
from typing import Any, Dict, Optional, Tuple

from w8_rl.utils.async_runner import AsyncRunner
from w8_rl.openenv.models import (
    W8RLAction,
    W8RLObservation,
    W8RLStepResult,
    W8RLState,
)

logger = logging.getLogger(__name__)

# Import OpenEnv base Environment for subclassing
try:
    from openenv_core import Environment
    _OPENENV_ENV_AVAILABLE = True
except ImportError:
    # Fallback to plain class if openenv-core not installed
    Environment = object
    _OPENENV_ENV_AVAILABLE = False


class W8RLEnvironment(Environment):
    """
    W8-RL OpenEnv Environment (server-side).

    Subclasses OpenEnv Environment base class.

    Wraps SWEBenchVisualEnv to provide OpenEnv-compatible interface.
    Runs inside Docker container, exposed via FastAPI.

    Per OpenEnv spec:
    - reset() initializes new episode
    - step() executes action, returns StepResult
    - state() returns current episode metadata (method, not property)
    - close() cleans up resources
    """

    def __init__(
        self,
        cdp_url: str = "http://localhost:9224",
        docker_network: str = "griddly-ray-w8-rl",
        max_turns: int = 30,
        dataset: str = "verified",
    ):
        """
        Initialize environment.

        Args:
            cdp_url: Chrome DevTools Protocol URL
            docker_network: Docker network for containers
            max_turns: Maximum turns before forced termination
            dataset: SWE-bench dataset ("verified" or "multimodal")
        """
        self.cdp_url = cdp_url
        self.docker_network = docker_network
        self.max_turns = max_turns
        self.dataset = dataset

        # Episode state
        self._episode_id: Optional[str] = None
        self._instance_id: Optional[str] = None
        self._step_count: int = 0
        self._done: bool = False

        # Lazy-loaded components
        self._visual_env = None
        self._task = None
        self._runner = AsyncRunner()

    def _run_async(self, coro):
        """Run async coroutine on background loop."""
        return self._runner.run(coro)

    async def _ensure_initialized(self, instance_id: str):
        """Lazy initialization of environment for specific instance."""
        if self._visual_env is None or self._instance_id != instance_id:
            from w8_rl.env.swe_bench_visual import SWEBenchVisualEnv
            from w8_rl.config import Config

            if self.dataset == "verified":
                from w8_rl.tasks.swebench_loader import SWEBenchVerifiedLoader
                loader = SWEBenchVerifiedLoader(ui_only=False)
            else:
                from w8_rl.tasks.swebench_loader import SWEBenchMultimodalLoader
                loader = SWEBenchMultimodalLoader()

            config = Config()
            config.cdp.url = self.cdp_url
            config.docker.network = self.docker_network

            self._task = loader.get_task(instance_id)
            self._visual_env = SWEBenchVisualEnv(config)
            self._instance_id = instance_id

    def reset(
        self,
        instance_id: Optional[str] = None,
        problem_statement: Optional[str] = None,
    ) -> W8RLObservation:
        """
        Reset environment for new episode.

        Per OpenEnv spec: Initializes new episode, returns initial observation.

        Args:
            instance_id: SWE-bench instance ID
            problem_statement: Optional override for problem statement

        Returns:
            Initial observation
        """
        if instance_id is None:
            raise ValueError("instance_id is required for reset")

        self._run_async(self._ensure_initialized(instance_id))

        # Reset visual env
        observation = self._run_async(self._visual_env.reset(self._task))

        # Initialize episode state
        self._episode_id = str(uuid.uuid4())
        self._step_count = 0
        self._done = False

        # Format initial prompt
        ps = problem_statement or self._task.problem_statement
        initial_prompt = self._format_initial_prompt(ps)

        return W8RLObservation(
            content=initial_prompt,
            metadata={
                "instance_id": self._instance_id,
                "repo": self._task.repo,
                "language": self._task.language,
                "task_url": observation.get("task_url", ""),
            },
        )

    def _format_initial_prompt(self, problem_statement: str) -> str:
        """Format initial prompt for LLM."""
        language = self._task.language
        repo = self._task.repo

        return f"""You are an expert {language} developer fixing a bug in {repo}.

## Problem Statement
{problem_statement}

## Available Actions
Respond with your reasoning in <thought>...</thought> tags, then an action in <action>...</action> tags.

Available action types (JSON format):
1. Search for files/code:
   {{"type": "search", "query": "pattern", "path": "."}}

2. Read a file:
   {{"type": "read", "path": "path/to/file"}}

3. Edit a file (provide full new content):
   {{"type": "edit", "path": "path/to/file", "content": "new file content"}}

4. Run a command:
   {{"type": "exec", "command": "{'pytest' if language == 'python' else 'npm test'}"}}

5. Submit your fix:
   {{"type": "submit"}}

## Instructions
1. First, search and read relevant files to understand the codebase
2. Identify the root cause of the bug
3. Make targeted edits to fix the issue
4. Run tests to verify your fix
5. Submit when confident the fix is correct

Begin by exploring the codebase to understand the bug.
"""

    def step(self, action: W8RLAction) -> W8RLStepResult:
        """
        Execute action in environment.

        Per OpenEnv spec: Returns StepResult with separate observation, reward, done.

        Args:
            action: Action to execute

        Returns:
            StepResult with observation, reward, done
        """
        if self._visual_env is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        if self._done:
            raise RuntimeError("Episode already done. Call reset() to start new episode.")

        self._step_count += 1

        # Convert W8RLAction to dict for visual env
        action_dict = action.to_dict()

        # Execute in visual env
        observation, reward, done, info = self._run_async(
            self._visual_env.step(action_dict)
        )

        # Check turn limit
        if self._step_count >= self.max_turns:
            done = True
            logger.info(f"Max turns ({self.max_turns}) reached")

        self._done = done

        # Format observation
        obs_text = self._format_observation(observation, info)

        return W8RLStepResult(
            observation=W8RLObservation(
                content=obs_text,
                metadata={
                    "action_type": action.type,
                    "turn": self._step_count,
                    "raw_observation": observation,
                    "info": info,
                },
            ),
            reward=reward if done else 0.0,  # SkyRL convention: reward only on done
            done=done,
        )

    def _format_observation(self, obs: Dict, info: Dict) -> str:
        """Format observation for LLM consumption."""
        parts = []

        if obs.get("exec_result"):
            result = obs["exec_result"]
            if len(result) > 5000:
                result = result[:2500] + "\n...[truncated]...\n" + result[-2500:]
            parts.append(f"Command output:\n```\n{result}\n```")

        if obs.get("file_content"):
            content = obs["file_content"]
            path = obs.get("path", "unknown")
            if len(content) > 10000:
                content = content[:5000] + "\n...[truncated]...\n" + content[-5000:]
            parts.append(f"File: {path}\n```\n{content}\n```")

        if obs.get("search_results"):
            results = obs["search_results"][:30]
            parts.append("Search results:\n" + "\n".join(f"  - {r}" for r in results))

        if obs.get("edit_result"):
            parts.append(f"Edit result: {obs['edit_result']}")

        if obs.get("error"):
            parts.append(f"Error: {obs['error']}")

        if obs.get("submitted"):
            tests_passed = info.get("tests_passed", False)
            patch_sim = info.get("patch_reward", {}).get("similarity", 0.0)
            parts.append(
                f"Submitted.\n"
                f"Tests passed: {tests_passed}\n"
                f"Patch similarity: {patch_sim:.2%}"
            )

        return "\n\n".join(parts) if parts else ""

    def state(self) -> W8RLState:
        """
        Get current episode state.

        Per OpenEnv spec: This is a METHOD (not property).

        Returns:
            Current state metadata
        """
        return W8RLState(
            episode_id=self._episode_id or "",
            step_count=self._step_count,
            instance_id=self._instance_id or "",
            task_url=getattr(self._task, "task_url", None) if self._task else None,
            repo=self._task.repo if self._task else None,
            language=self._task.language if self._task else None,
        )

    def close(self) -> None:
        """
        Clean up environment resources.

        Per OpenEnv spec: Called when episode ends or client disconnects.
        """
        if self._visual_env:
            try:
                self._run_async(self._visual_env.close())
            except Exception as e:
                logger.warning(f"Error closing visual env: {e}")
            self._visual_env = None

        self._runner.close()

        self._episode_id = None
        self._instance_id = None
        self._step_count = 0
        self._done = False

    def __enter__(self) -> "W8RLEnvironment":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Context manager exit with cleanup."""
        self.close()
        return False
