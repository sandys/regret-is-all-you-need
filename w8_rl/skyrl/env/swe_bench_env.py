"""
SkyRL-compatible environment wrapper for SWE-bench visual tasks.

Provides BaseTextEnv implementation that wraps our Docker-based
SWEBenchVisualEnv for use with SkyRL's training framework.

Per SkyRL spec:
- init() accepts ConversationType (List[Message])
- step() returns BaseTextEnvStepOutput (TypedDict)
- Tracks turns via self.turns (not _turn_count)
- Provides get_metrics()
"""

import asyncio
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from w8_rl.skyrl.env.base_text_env import (
    BaseTextEnv,
    BaseTextEnvStepOutput,
    ConversationType,
    Message,
)
from w8_rl.skyrl.reward.multi_signal import (
    RewardWeights,
    compute_skyrl_reward,
    DEFAULT_REWARD_WEIGHTS,
)

logger = logging.getLogger(__name__)


class SWEBenchSkyRLEnv(BaseTextEnv):
    """
    SkyRL-compatible wrapper for SWE-bench visual environment.

    Bridges:
    - SkyRL's text-based step(action: str) interface
    - Our Docker-based sandbox execution
    - Multi-signal ChromiumRL rewards

    Usage:
        env = SWEBenchSkyRLEnv(instance_id="django__django-12345")

        # ConversationType input (SkyRL spec)
        prompt_conv, meta = env.init([{"role": "user", "content": problem_statement}])

        for response in model_responses:
            result = env.step(response)
            if result["done"]:  # TypedDict uses dict access
                break

        env.close()
    """

    def __init__(
        self,
        instance_id: str,
        cdp_url: str = "http://localhost:9224",
        docker_network: str = "griddly-ray-w8-rl",
        max_turns: int = 30,
        reward_weights: Optional[Dict[str, float]] = None,
        dataset: str = "verified",
    ):
        """
        Initialize the SkyRL environment wrapper.

        Args:
            instance_id: SWE-bench task identifier
            cdp_url: Chrome DevTools Protocol URL for browser connection
            docker_network: Docker network for container communication
            max_turns: Maximum number of agent turns before termination
            reward_weights: Custom reward weights (uses defaults if None)
            dataset: Which dataset ("verified" or "multimodal")
        """
        # Initialize base class (sets self.turns, self.max_turns, tool_groups)
        super().__init__()

        self.instance_id = instance_id
        self.cdp_url = cdp_url
        self.docker_network = docker_network
        self.max_turns = max_turns  # Override base class default
        self.dataset = dataset

        # Reward configuration
        self.reward_weights = RewardWeights(
            weights=reward_weights or DEFAULT_REWARD_WEIGHTS.copy()
        )

        # Lazy-loaded components
        self._visual_env = None
        self._task = None
        self._config = None
        self._event_loop = None

        # Episode state
        self._tests_passed = False
        self._agent_made_changes = False
        self._final_reward = 0.0
        self._reward_components: Dict[str, float] = {}

    def _get_event_loop(self) -> asyncio.AbstractEventLoop:
        """Get or create an event loop for async operations."""
        if self._event_loop is None or self._event_loop.is_closed():
            self._event_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._event_loop)
        return self._event_loop

    def _run_async(self, coro):
        """Run an async coroutine synchronously."""
        loop = self._get_event_loop()
        return loop.run_until_complete(coro)

    async def _ensure_initialized(self):
        """Lazy initialization of heavy resources."""
        if self._visual_env is None:
            from w8_rl.env.swe_bench_visual import SWEBenchVisualEnv
            from w8_rl.config import Config

            if self.dataset == "verified":
                from w8_rl.tasks.swebench_loader import SWEBenchVerifiedLoader
                loader = SWEBenchVerifiedLoader(ui_only=False)
            else:
                from w8_rl.tasks.swebench_loader import SWEBenchMultimodalLoader
                loader = SWEBenchMultimodalLoader()

            self._config = Config()
            self._config.cdp.url = self.cdp_url
            self._config.docker.network = self.docker_network

            self._task = loader.get_task(self.instance_id)
            self._visual_env = SWEBenchVisualEnv(self._config)

    def init(self, prompt: ConversationType) -> Tuple[ConversationType, Dict[str, Any]]:
        """
        Initialize the environment for a new episode.

        Per SkyRL spec: Accepts ConversationType (not str).

        Args:
            prompt: Initial conversation, e.g.:
                   [{"role": "user", "content": "Fix this bug: ..."}]

        Returns:
            Tuple of (initial_conversation, metadata)
        """
        self._run_async(self._ensure_initialized())

        # Reset visual env
        observation = self._run_async(self._visual_env.reset(self._task))

        # Reset turn counter (use self.turns per SkyRL spec)
        self.turns = 0

        # Reset episode state
        self._tests_passed = False
        self._agent_made_changes = False
        self._final_reward = 0.0
        self._reward_components = {}

        # Extract problem statement from prompt if provided
        problem_statement = None
        for msg in prompt:
            if msg.get("role") == "user":
                problem_statement = msg.get("content", "")
                break

        # Use task's problem statement if not in prompt
        ps = problem_statement or self._task.problem_statement

        # Format initial prompt for LLM
        initial_prompt = self._format_initial_prompt(ps)

        # Return as ConversationType
        initial_conversation: ConversationType = [
            {"role": "user", "content": initial_prompt}
        ]

        metadata = {
            "instance_id": self.instance_id,
            "repo": self._task.repo,
            "task_url": observation.get("task_url", ""),
            "language": self._task.language,
        }

        return initial_conversation, metadata

    def _format_initial_prompt(self, problem_statement: str) -> str:
        """Format the initial prompt for the LLM."""
        language = self._task.language
        repo = self._task.repo

        prompt = f"""You are an expert {language} developer fixing a bug in {repo}.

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
        return prompt

    def step(self, action: str) -> BaseTextEnvStepOutput:
        """
        Execute agent's text action.

        Args:
            action: LLM output containing thought and action JSON

        Returns:
            BaseTextEnvStepOutput (TypedDict) with observations, reward, done, metadata
        """
        # Use self.turns per SkyRL spec
        self.turns += 1

        # Parse action from LLM output
        parsed_action = self._parse_action(action)

        # Execute in visual env
        observation, reward, done, info = self._run_async(
            self._visual_env.step(parsed_action)
        )

        # Check turn limit
        if self.turns >= self.max_turns:
            done = True
            logger.info(f"Max turns ({self.max_turns}) reached")

        # Format observation for LLM
        obs_text = self._format_observation(observation, info)

        # Compute flattened reward using our multi-signal system
        scalar_reward, reward_components = compute_skyrl_reward(info, self.reward_weights)

        # Only return reward on episode end (SkyRL convention)
        final_reward = scalar_reward if done else 0.0

        # Store episode state for get_metrics()
        if done:
            self._tests_passed = info.get("tests_passed", False)
            self._agent_made_changes = len(info.get("patch_reward", {}).get("agent_files", [])) > 0
            self._final_reward = scalar_reward
            self._reward_components = reward_components

        # Return as ConversationType (list of messages)
        observations: ConversationType = [
            {"role": "user", "content": obs_text}
        ] if obs_text else []

        # Return TypedDict (use dict literal, not constructor)
        return BaseTextEnvStepOutput(
            observations=observations,
            reward=final_reward,
            done=done,
            metadata={
                "turn": self.turns,
                "action_type": parsed_action.get("type", "unknown"),
                "tests_passed": info.get("tests_passed", False),
                "agent_made_changes": len(info.get("patch_reward", {}).get("agent_files", [])) > 0,
                "reward_components": reward_components,
                "scalar_reward": scalar_reward,
                "chromiumrl": info.get("chromiumrl_reward", {}),
            },
            postprocessed_action=json.dumps(parsed_action),
        )

    def _parse_action(self, llm_output: str) -> Dict[str, Any]:
        """
        Parse action JSON from LLM output.

        Looks for <action>...</action> tags containing JSON.
        """
        # Try to find action in tags
        action_match = re.search(r"<action>(.*?)</action>", llm_output, re.DOTALL)
        if action_match:
            action_str = action_match.group(1).strip()
            try:
                return json.loads(action_str)
            except json.JSONDecodeError as e:
                logger.warning(f"Failed to parse action JSON: {e}")
                return {"type": "unknown", "raw": action_str}

        # Fallback: try to find raw JSON
        try:
            # Look for JSON object pattern
            json_match = re.search(r'\{[^{}]*"type"[^{}]*\}', llm_output)
            if json_match:
                return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

        return {"type": "unknown", "raw": llm_output[:500]}

    def _format_observation(self, obs: Dict, info: Dict) -> str:
        """Format observation for LLM consumption."""
        parts = []

        # Command execution result
        if obs.get("exec_result"):
            result = obs["exec_result"]
            # Truncate long outputs
            if len(result) > 5000:
                result = result[:2500] + "\n...[truncated]...\n" + result[-2500:]
            parts.append(f"Command output:\n```\n{result}\n```")

        # File content
        if obs.get("file_content"):
            content = obs["file_content"]
            path = obs.get("path", "unknown")
            # Truncate long files
            if len(content) > 10000:
                content = content[:5000] + "\n...[truncated]...\n" + content[-5000:]
            parts.append(f"File: {path}\n```\n{content}\n```")

        # Search results
        if obs.get("search_results"):
            results = obs["search_results"][:30]  # Limit to 30 results
            parts.append("Search results:\n" + "\n".join(f"  - {r}" for r in results))

        # Edit confirmation
        if obs.get("edit_result"):
            parts.append(f"Edit result: {obs['edit_result']}")

        # Error
        if obs.get("error"):
            parts.append(f"Error: {obs['error']}")

        # Submission result
        if obs.get("submitted"):
            tests_passed = info.get("tests_passed", False)
            patch_sim = info.get("patch_reward", {}).get("similarity", 0.0)
            parts.append(
                f"Submitted.\n"
                f"Tests passed: {tests_passed}\n"
                f"Patch similarity: {patch_sim:.2%}"
            )

        return "\n\n".join(parts) if parts else ""

    def get_metrics(self) -> Dict[str, Any]:
        """
        Get metrics for this episode.

        Per SkyRL spec: Returns dict with episode metrics.

        Returns:
            Dict with turns, max_turns, and W8-RL specific metrics
        """
        # Start with base metrics
        metrics = super().get_metrics()

        # Add W8-RL specific metrics
        metrics.update({
            "instance_id": self.instance_id,
            "tests_passed": self._tests_passed,
            "agent_made_changes": self._agent_made_changes,
            "final_reward": self._final_reward,
            "reward_components": self._reward_components,
        })

        return metrics

    def close(self):
        """Cleanup resources."""
        if self._visual_env:
            try:
                self._run_async(self._visual_env.close())
            except Exception as e:
                logger.warning(f"Error closing visual env: {e}")

        if self._event_loop and not self._event_loop.is_closed():
            self._event_loop.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
