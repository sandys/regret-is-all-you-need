"""
SkyRL Stub Runner for OpenHands Evaluation.

Runs rollouts using RayBackedTextEnv with configurable policies.

Per CODEX-RAY-SERVE.md:
- Wires in task scheduling, horizon policy, early stop
- Outputs results to JSONL for analysis
- Uses Ray for distributed execution
- Supports --policy flag (default: openhands)

Usage:
    # Using stub policy (for testing)
    python -m w8_rl.skyrl.stub_runner --task design2code_0000 --episodes 1 --policy random

    # Using OpenHands policy (for evaluation)
    python -m w8_rl.skyrl.stub_runner --task design2code_0000 --episodes 1 --policy openhands
"""

import argparse
import asyncio
import concurrent.futures
import json
import logging
import os
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import ray

from w8_rl.rollout.config import RolloutConfig
from w8_rl.skyrl.env.base_text_env import ConversationType
from w8_rl.skyrl.env.ray_backed_env import RayBackedTextEnv

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from w8_rl.tasks.spec import TaskSpec


@dataclass
class EpisodeResult:
    """Result from a single episode."""

    task_id: str
    episode: int
    total_steps: int
    total_reward: float
    final_url: str
    termination_reason: Optional[str]
    duration_s: float
    metrics: Dict[str, Any]


@dataclass
class StepResult:
    """Result from a single step (for reward curves)."""

    task_id: str
    episode: int
    step: int
    reward: float
    done: bool
    termination_reason: Optional[str]
    timestamp_s: float


class BasePolicy(ABC):
    """Abstract base class for policies."""

    @abstractmethod
    def reset(self) -> None:
        """Reset policy state for new episode."""
        pass

    @abstractmethod
    def get_action(self, conversation: ConversationType) -> str:
        """
        Generate action from conversation.

        Args:
            conversation: Current conversation history

        Returns:
            Action string
        """
        pass

    def close(self) -> None:
        """Optional cleanup hook."""
        return None


class RandomPolicy(BasePolicy):
    """
    Random/stub policy for testing rollouts.

    Generates simple actions for testing the environment flow.
    Not intended for actual task completion.
    """

    def __init__(self, max_steps: int = 30):
        self.max_steps = max_steps
        self.step_count = 0

    def reset(self) -> None:
        """Reset policy state."""
        self.step_count = 0

    def get_action(self, conversation: ConversationType) -> str:
        """
        Generate random/test action from conversation.

        Args:
            conversation: Current conversation history

        Returns:
            Action string
        """
        self.step_count += 1

        # Terminate after a few steps for testing
        if self.step_count >= min(5, self.max_steps):
            return '<action type="finish"/>'

        # Alternate between noop and scroll for testing
        if self.step_count % 2 == 0:
            return '<action type="scroll" direction="down" amount="100"/>'
        else:
            return '<action type="noop"/>'


class OpenHandsPolicy(BasePolicy):
    """
    OpenHands policy for real task evaluation.

    Uses OpenHands LLM agent to generate actions from observations.
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        max_steps: int = 30,
        task_spec: Optional["TaskSpec"] = None,
    ):
        """
        Initialize OpenHands policy.

        Args:
            model: LLM model to use (default: gemini-2.0-flash)
            max_steps: Maximum steps per episode
        """
        self.model = model
        self.max_steps = max_steps
        self.step_count = 0
        self._llm_client = None
        self._task_spec = task_spec
        self._cached_submit_action: Optional[str] = None
        self._coro_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._coro_timeout_s = float(os.getenv("W8RL_OPENHANDS_CORO_TIMEOUT_S", "120"))

    def reset(self) -> None:
        """Reset policy state."""
        self.step_count = 0
        self._cached_submit_action = None

    def _ensure_client(self):
        """Ensure LLM client is initialized."""
        if self._llm_client is not None:
            return

        # Design2Code uses OpenHandsAgent.solve_design2code
        if self._task_spec is not None and self._task_spec.is_design2code:
            from w8_rl.openhands.agent import OpenHandsAgent
            self._llm_client = OpenHandsAgent(model=self.model)
            logger.info(f"Initialized OpenHands agent for Design2Code with model {self.model}")
            return

        # Fallback: use Gemini directly for action generation
        try:
            import google.generativeai as genai
            if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
                genai.configure()
            self._llm_client = genai.GenerativeModel(self.model)
            logger.info(f"Initialized Gemini model {self.model} directly")
        except Exception as e:
            logger.error(f"Failed to initialize LLM client: {e}")
            raise RuntimeError(f"Cannot initialize OpenHands policy: {e}")

    def get_action(self, conversation: ConversationType) -> str:
        """
        Generate action using OpenHands/LLM.

        Args:
            conversation: Current conversation history

        Returns:
            Action string from LLM
        """
        self._ensure_client()
        self.step_count += 1

        try:
            # Design2Code: one-shot HTML generation, then submit
            if self._task_spec is not None and self._task_spec.is_design2code:
                if self._cached_submit_action is None:
                    result = self._run_coroutine_sync(
                        self._llm_client.solve_design2code(
                            instance_id=self._task_spec.instance_id,
                            reference_image_path=str(self._task_spec.reference_image),
                            problem_statement=self._task_spec.problem_statement,
                            temperature=0.0,
                        )
                    )
                    if not result.success or not result.patch:
                        raise RuntimeError(f"Gemini generation failed: {result.error}")
                    payload = {"type": "submit", "content": result.patch}
                    self._cached_submit_action = f"<action>{json.dumps(payload)}</action>"
                return self._cached_submit_action

            # Build prompt from conversation
            prompt = self._build_prompt(conversation)

            # Direct Gemini call
            response = self._llm_client.generate_content(prompt)
            response = response.text

            logger.debug(f"OpenHands policy generated: {response[:200]}...")
            return response

        except Exception as e:
            logger.error(f"OpenHands policy error: {e}")
            # Fallback to finish on error
            return '<action type="finish"/>'

    def _build_prompt(self, conversation: ConversationType) -> str:
        """Build prompt from conversation for LLM."""
        parts = []
        for msg in conversation:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"[{role.upper()}]: {content}")

        prompt = "\n\n".join(parts)
        prompt += "\n\n[ASSISTANT]: Based on the above, I will now take the following action:\n"
        return prompt

    def _run_coroutine_sync(self, coro):
        """Run coroutine safely even if an event loop is already running."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        if self._coro_executor is None:
            self._coro_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        future = self._coro_executor.submit(asyncio.run, coro)
        return future.result(timeout=self._coro_timeout_s)

    def close(self) -> None:
        """Clean up any background resources."""
        if self._coro_executor:
            self._coro_executor.shutdown(wait=True)
            self._coro_executor = None


# Alias for backwards compatibility
StubPolicy = RandomPolicy


def get_policy(
    policy_name: str,
    max_steps: int = 30,
    task_spec: Optional["TaskSpec"] = None,
) -> BasePolicy:
    """
    Get policy by name.

    Args:
        policy_name: Policy name ('random', 'stub', 'openhands')
        max_steps: Maximum steps per episode

    Returns:
        Policy instance
    """
    policy_name = policy_name.lower()

    if policy_name in ("random", "stub"):
        return RandomPolicy(max_steps=max_steps)
    elif policy_name == "openhands":
        return OpenHandsPolicy(max_steps=max_steps, task_spec=task_spec)
    else:
        logger.warning(f"Unknown policy '{policy_name}', using random")
        return RandomPolicy(max_steps=max_steps)


def run_episode(
    env: RayBackedTextEnv,
    policy: BasePolicy,
    task_id: str,
    episode_num: int,
) -> tuple[EpisodeResult, List[StepResult]]:
    """
    Run a single episode.

    Args:
        env: RayBackedTextEnv instance
        policy: Policy to use for actions
        task_id: Task identifier
        episode_num: Episode number

    Returns:
        EpisodeResult with episode statistics
    """
    start_time = time.time()
    policy.reset()

    # Initialize episode
    prompt: ConversationType = [
        {
            "role": "user",
            "content": f"Task: {task_id}\n\nComplete this task.",
        }
    ]

    conversation, init_metadata = env.init(prompt)
    logger.info(f"Episode {episode_num} initialized for task {task_id}")

    total_reward = 0.0
    total_steps = 0
    termination_reason = None

    step_results: List[StepResult] = []

    # Run episode loop
    while True:
        # Get action from policy
        action = policy.get_action(conversation)
        logger.debug(f"Step {total_steps}: action={action[:50]}...")

        # Execute step
        result = env.step(action)

        total_steps += 1
        total_reward += result["reward"]
        conversation = result["observations"]

        # Record step result for reward curves
        step_results.append(
            StepResult(
                task_id=task_id,
                episode=episode_num,
                step=total_steps,
                reward=result["reward"],
                done=result["done"],
                termination_reason=result.get("metadata", {}).get("termination_reason"),
                timestamp_s=time.time(),
            )
        )

        # Check termination
        if result["done"]:
            termination_reason = result.get("metadata", {}).get("termination_reason")
            break

        # Safety limit
        if total_steps >= env.max_turns:
            termination_reason = "max_steps"
            break

    duration_s = time.time() - start_time
    metrics = env.get_metrics()

    logger.info(
        f"Episode {episode_num} completed: steps={total_steps}, "
        f"reward={total_reward:.4f}, reason={termination_reason}"
    )

    return EpisodeResult(
        task_id=task_id,
        episode=episode_num,
        total_steps=total_steps,
        total_reward=total_reward,
        final_url=metrics.get("final_url", ""),
        termination_reason=termination_reason,
        duration_s=duration_s,
        metrics=metrics,
    ), step_results


def run_evaluation(
    task_id: str,
    num_episodes: int,
    output_path: Path,
    config: Optional[RolloutConfig] = None,
    policy_name: str = "random",
) -> List[EpisodeResult]:
    """
    Run evaluation for a task.

    Args:
        task_id: Task to evaluate
        num_episodes: Number of episodes to run
        output_path: Path to write JSONL results
        config: Optional RolloutConfig
        policy_name: Policy to use ('random', 'openhands')

    Returns:
        List of EpisodeResults
    """
    config = config or RolloutConfig()
    results: List[EpisodeResult] = []
    steps_output_path = output_path.with_suffix(".steps.jsonl")
    steps_csv_path = output_path.with_suffix(".steps.csv")

    # Load task spec for OpenHands Design2Code flow
    task_spec = None
    try:
        from w8_rl.tasks.executor import TaskExecutor
        task_spec = TaskExecutor().load_task(task_id)
    except Exception as e:
        logger.warning(f"Failed to load TaskSpec for {task_id}: {e}")

    # Create environment and policy
    env = RayBackedTextEnv(config=config)
    policy = get_policy(policy_name, max_steps=config.max_steps, task_spec=task_spec)
    logger.info(f"Using policy: {policy_name} ({type(policy).__name__})")

    try:
        for episode in range(num_episodes):
            logger.info(f"Starting episode {episode + 1}/{num_episodes}")

            result, step_results = run_episode(env, policy, task_id, episode)
            results.append(result)

            # Write episode result immediately
            with open(output_path, "a") as f:
                f.write(json.dumps(asdict(result)) + "\n")

            # Write step results (reward curves)
            with open(steps_output_path, "a") as f:
                for step in step_results:
                    f.write(json.dumps(asdict(step)) + "\n")

            # Append CSV rows
            import csv
            write_header = not steps_csv_path.exists()
            with open(steps_csv_path, "a", newline="") as csvf:
                writer = csv.DictWriter(
                    csvf,
                    fieldnames=[
                        "task_id",
                        "episode",
                        "step",
                        "reward",
                        "done",
                        "termination_reason",
                        "timestamp_s",
                    ],
                )
                if write_header:
                    writer.writeheader()
                for step in step_results:
                    writer.writerow(asdict(step))

    finally:
        try:
            policy.close()
        finally:
            env.close()

    return results


def print_summary(results: List[EpisodeResult]):
    """Print summary statistics."""
    if not results:
        print("No results to summarize")
        return

    total_steps = sum(r.total_steps for r in results)
    total_reward = sum(r.total_reward for r in results)
    total_duration = sum(r.duration_s for r in results)

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Task: {results[0].task_id}")
    print(f"Episodes: {len(results)}")
    print(f"Total steps: {total_steps}")
    print(f"Avg steps/episode: {total_steps / len(results):.1f}")
    print(f"Total reward: {total_reward:.4f}")
    print(f"Avg reward/episode: {total_reward / len(results):.4f}")
    print(f"Total duration: {total_duration:.2f}s")
    print(f"Avg duration/episode: {total_duration / len(results):.2f}s")

    # Termination reasons
    reasons = {}
    for r in results:
        reason = r.termination_reason or "unknown"
        reasons[reason] = reasons.get(reason, 0) + 1

    print("\nTermination reasons:")
    for reason, count in sorted(reasons.items()):
        print(f"  {reason}: {count}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run SkyRL evaluation for W8-RL tasks"
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task ID to evaluate (e.g., design2code_0000)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to run (default: 1)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/tmp/skyrl_results.jsonl",
        help="Output path for JSONL results",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=30,
        help="Maximum steps per episode (default: 30)",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default="openhands",
        choices=["random", "stub", "openhands"],
        help="Policy to use (default: openhands)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Initialize Ray
    if not ray.is_initialized():
        ray_address = os.getenv("RAY_ADDRESS")
        if ray_address:
            # Explicit address from environment (e.g., "ray-head:6379")
            ray.init(address=ray_address, ignore_reinit_error=True)
            logger.info(f"Connected to Ray at {ray_address}: {ray.cluster_resources()}")
        else:
            # Fall back to auto-discovery (for local development)
            ray.init(address="auto")
            logger.info(f"Connected to Ray cluster: {ray.cluster_resources()}")

    # Create config
    config = RolloutConfig()
    config.max_steps = args.max_steps

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Clear output file
    if output_path.exists():
        output_path.unlink()
    steps_output_path = output_path.with_suffix(".steps.jsonl")
    steps_csv_path = output_path.with_suffix(".steps.csv")
    if steps_output_path.exists():
        steps_output_path.unlink()
    if steps_csv_path.exists():
        steps_csv_path.unlink()

    logger.info(f"Starting evaluation: task={args.task}, episodes={args.episodes}, policy={args.policy}")
    logger.info(f"Output: {output_path}")

    # Run evaluation
    results = run_evaluation(
        task_id=args.task,
        num_episodes=args.episodes,
        output_path=output_path,
        config=config,
        policy_name=args.policy,
    )

    # Print summary
    print_summary(results)

    logger.info(f"Results written to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
