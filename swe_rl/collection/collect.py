"""
Trajectory collection for supervised fine-tuning.

Collects agent interaction traces as the agent attempts to fix bugs.
"""

import asyncio
import logging
from pathlib import Path
from typing import List, Optional

from ..agent.codeact_agent import CodeActAgent, MultimodalCodeActAgent
from ..config import Config, load_config
from ..env.swe_bench_visual import SWEBenchVisualEnv
from ..tasks.swebench_loader import SWEBenchMultimodalLoader
from ..tasks.task import Task
from .trajectory import Trajectory

logger = logging.getLogger(__name__)


async def collect_trajectory(
    env: SWEBenchVisualEnv,
    agent: CodeActAgent,
    task: Task,
    config: Config,
) -> Trajectory:
    """
    Collect a single trajectory for a task.

    Args:
        env: The RL environment
        agent: The agent to use
        task: The task to solve
        config: Configuration

    Returns:
        Trajectory object with all steps
    """
    trajectory = Trajectory(
        instance_id=task.instance_id,
        problem_statement=task.problem_statement,
        agent_name="gemini",
        agent_model=config.llm.model,
    )
    trajectory.start()

    try:
        # Reset environment and agent
        observation = await env.reset(task)
        agent.reset(task.problem_statement)

        # Store gold screenshot
        if config.collection.save_screenshots and env.gold_screenshot:
            trajectory.gold_screenshot = env.gold_screenshot

        done = False
        step = 0

        while not done and step < config.environment.max_steps:
            logger.info(f"Step {step + 1}/{config.environment.max_steps}")

            # Get action from agent
            action = await agent.act(observation)

            # Record step (without rewards yet)
            traj_step = trajectory.add_step(
                observation=_sanitize_observation(observation, config),
                action=action,
                thought=action.get("thought", ""),
            )

            # Execute action
            observation, reward, done, info = await env.step(action)

            # Extract ChromiumRL rewards
            cr = info.get("chromiumrl_reward", {})

            # Record rewards (includes ChromiumRL signals)
            trajectory.add_reward(
                step_index=step,
                test_reward=info.get("test_reward", 0.0),
                visual_reward=info.get("visual_reward", 0.0),
                composite_reward=reward,
                chromiumrl_layout=cr.get("layout_timing", 0.0),
                chromiumrl_cls=cr.get("cls_attribution", 0.0),
                chromiumrl_compositor=cr.get("compositor", 0.0),
                chromiumrl_touch=cr.get("touch_fidelity", 0.0),
            )

            # Store multi-signal breakdown in step metadata
            if "multi_signal_reward" in info:
                traj_step.metadata["multi_signal_reward"] = info["multi_signal_reward"]

            # Save intermediate if configured
            if config.collection.save_intermediate:
                save_path = Path(config.collection.output_dir) / f"{task.instance_id}_partial.json"
                trajectory.save(str(save_path))

            step += 1

        # Mark completion
        # Success requires:
        # 1. Agent made some code changes (can't succeed without changing anything)
        # 2. Tests passed
        # 3. Visual reward above threshold
        patch_info = info.get("patch_reward", {})
        agent_made_changes = len(patch_info.get("agent_files", [])) > 0
        tests_passed = info.get("tests_passed", False)
        visual_ok = trajectory.final_visual_reward > 0.85

        success = agent_made_changes and tests_passed and visual_ok

        if not agent_made_changes and tests_passed:
            logger.warning("Tests passed but agent made no code changes - not marking as success")

        trajectory.complete(success=success)

    except Exception as e:
        logger.error(f"Error collecting trajectory for {task.instance_id}: {e}")
        trajectory.complete(success=False, error=str(e))

    return trajectory


def _sanitize_observation(observation: dict, config: Config) -> dict:
    """
    Sanitize observation for storage.

    Optionally removes large data like screenshots.
    """
    result = {}
    for key, value in observation.items():
        if key == "screenshot":
            if config.collection.save_screenshots:
                result[key] = value
            else:
                result[key] = "[screenshot omitted]"
        else:
            result[key] = value
    return result


async def collect_trajectories(
    task_ids: List[str],
    config: Optional[Config] = None,
    config_path: Optional[str] = None,
) -> List[Trajectory]:
    """
    Collect trajectories for multiple tasks.

    Args:
        task_ids: List of task instance IDs to collect
        config: Configuration (optional)
        config_path: Path to config file (optional)

    Returns:
        List of collected trajectories
    """
    config = config or load_config(config_path)

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format=config.log_format,
    )

    # Create output directory
    output_dir = Path(config.collection.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load tasks
    loader = SWEBenchMultimodalLoader()
    tasks = [loader.get_task(task_id) for task_id in task_ids]

    logger.info(f"Collecting trajectories for {len(tasks)} tasks")

    # Create environment and agent
    env = SWEBenchVisualEnv(config)
    agent = MultimodalCodeActAgent(config.llm)

    trajectories = []

    try:
        for i, task in enumerate(tasks):
            logger.info(f"[{i+1}/{len(tasks)}] Processing task: {task.instance_id}")

            trajectory = await collect_trajectory(env, agent, task, config)

            # Save trajectory
            save_path = output_dir / f"{task.instance_id}.json"
            trajectory.save(str(save_path))

            trajectories.append(trajectory)

            # Log summary
            status = "SUCCESS" if trajectory.success else "FAILED"
            logger.info(
                f"  {status}: {trajectory.total_steps} steps, "
                f"visual={trajectory.final_visual_reward:.3f}, "
                f"test={trajectory.final_test_reward:.3f}"
            )

    finally:
        await env.close()

    # Log overall summary
    successful = sum(1 for t in trajectories if t.success)
    logger.info(f"Collection complete: {successful}/{len(trajectories)} successful")

    return trajectories


def main():
    """CLI entry point for trajectory collection."""
    import argparse

    parser = argparse.ArgumentParser(description="Collect agent trajectories")
    parser.add_argument(
        "--task",
        type=str,
        nargs="+",
        help="Task instance ID(s) to collect",
    )
    parser.add_argument(
        "--repo",
        type=str,
        help="Collect all tasks from a repository",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory for trajectories",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        help="Maximum number of tasks to process",
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config if Path(args.config).exists() else None)

    if args.output:
        config.collection.output_dir = args.output

    # Determine tasks to collect
    task_ids = []

    if args.task:
        task_ids = args.task
    elif args.repo:
        loader = SWEBenchMultimodalLoader()
        tasks = loader.get_tasks_by_repo(args.repo)
        task_ids = [t.instance_id for t in tasks]
    else:
        # Default: list available tasks
        loader = SWEBenchMultimodalLoader()
        print("Available repositories:")
        for repo in loader.list_repos():
            tasks = loader.get_tasks_by_repo(repo)
            print(f"  {repo}: {len(tasks)} tasks")
        print("\nUse --task <id> or --repo <repo> to collect trajectories")
        return

    if args.max_tasks:
        task_ids = task_ids[: args.max_tasks]

    print(f"Collecting trajectories for {len(task_ids)} tasks...")

    # Run collection
    asyncio.run(collect_trajectories(task_ids, config))


if __name__ == "__main__":
    main()
