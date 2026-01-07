#!/usr/bin/env python3
"""
Run a single task for debugging.

Usage:
    python scripts/run_single.py chartjs__Chart.js-8650
"""

import asyncio
import logging
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from swe_rl.agent.codeact_agent import MultimodalCodeActAgent
from swe_rl.config import load_config
from swe_rl.env.swe_bench_visual import SWEBenchVisualEnv
from swe_rl.tasks.swebench_loader import SWEBenchMultimodalLoader


async def run_single_task(task_id: str, config_path: str = None):
    """Run a single task interactively."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Load config
    config = load_config(config_path)

    # Load task
    loader = SWEBenchMultimodalLoader()
    task = loader.get_task(task_id)

    logger.info(f"Task: {task.instance_id}")
    logger.info(f"Repo: {task.repo}")
    logger.info(f"Problem:\n{task.problem_statement[:500]}...")

    # Create environment and agent
    env = SWEBenchVisualEnv(config)
    agent = MultimodalCodeActAgent(config.llm)

    try:
        # Reset
        logger.info("Resetting environment...")
        observation = await env.reset(task)
        agent.reset(task.problem_statement)

        logger.info("Environment ready!")
        logger.info(f"Task URL: {env._get_task_url()}")

        # Interactive loop
        done = False
        step = 0

        while not done and step < config.environment.max_steps:
            print(f"\n{'='*60}")
            print(f"Step {step + 1}")
            print("="*60)

            # Get action from agent
            action = await agent.act(observation)

            print(f"Thought: {action.get('thought', 'N/A')[:200]}...")
            print(f"Action: {action.get('type', 'unknown')}")

            # Ask user to continue
            user_input = input("\nPress Enter to execute (or 'q' to quit): ")
            if user_input.lower() == 'q':
                break

            # Execute
            observation, reward, done, info = await env.step(action)

            print(f"\nReward: {reward:.4f}")
            print(f"Visual: {info.get('visual_reward', 0):.4f}")
            print(f"Test: {info.get('test_reward', 0):.4f}")
            print(f"Done: {done}")

            step += 1

        print("\n" + "="*60)
        print("Session complete!")
        print(f"Total steps: {step}")

    finally:
        await env.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run a single task for debugging")
    parser.add_argument("task_id", type=str, help="Task instance ID")
    parser.add_argument("--config", type=str, help="Path to config file")

    args = parser.parse_args()

    asyncio.run(run_single_task(args.task_id, args.config))


if __name__ == "__main__":
    main()
