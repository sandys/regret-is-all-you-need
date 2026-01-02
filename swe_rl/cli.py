"""
SWE-RL Command Line Interface.

Main entry point for running the agent inside Docker.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from .agent.codeact_agent import CodeActAgent
from .browser.cdp_client import CDPClient
from .collection.trajectory import Trajectory
from .config import Config, load_config
from .runtime.sandbox import SWEBenchSandbox
from .tasks.swebench_loader import SWEBenchMultimodalLoader

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def run_single_task(
    instance_id: str,
    config: Config,
    output_dir: Path,
    force_rebuild: bool = False,
) -> dict:
    """
    Run the agent on a single SWE-bench task.

    Returns stats dictionary.
    """
    logger.info(f"=" * 60)
    logger.info(f"Running task: {instance_id}")
    logger.info(f"=" * 60)

    # Load task
    loader = SWEBenchMultimodalLoader()
    task = loader.get_task(instance_id)

    if not task:
        logger.error(f"Task not found: {instance_id}")
        return {"error": f"Task not found: {instance_id}"}

    logger.info(f"Task: {task.instance_id}")
    logger.info(f"Repo: {task.repo}")
    logger.info(f"Problem: {task.problem_statement[:200]}...")

    # Create run directory
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_dir / instance_id.replace("/", "_") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Initialize trajectory
    trajectory = Trajectory(
        instance_id=instance_id,
        problem_statement=task.problem_statement,
        agent_model=config.llm.model,
    )
    trajectory.start()

    # Initialize components
    agent = CodeActAgent(config.llm)
    cdp = CDPClient(ws_url=config.cdp.url)

    stats = {
        "instance_id": instance_id,
        "run_id": run_id,
        "started_at": trajectory.started_at,
        "success": False,
        "error": None,
    }

    sandbox = None
    try:
        # Start sandbox
        sandbox = SWEBenchSandbox(task=task, network=config.docker.network)
        if not await sandbox.start(force_rebuild=force_rebuild):
            raise RuntimeError("Failed to start sandbox")

        # Connect CDP for visual rewards (if available)
        cdp_connected = False
        try:
            if await cdp.wait_for_ready(timeout=10):
                await cdp.connect()
                await cdp.set_desktop_mode()
                cdp_connected = True
                logger.info("CDP connected for visual rewards")
        except Exception as e:
            logger.warning(f"CDP not available (visual rewards disabled): {e}")

        # Reset agent
        agent.reset(task.problem_statement)

        # Initial observation
        files = await sandbox.list_files(".", "*.py")
        files.extend(await sandbox.list_files(".", "*.js"))
        observation = {
            "files": files[:50],  # Limit to 50 files
            "workdir": "/testbed",
            "task": task.problem_statement,
        }

        # Agent loop
        done = False
        step = 0
        max_steps = config.environment.max_steps

        while not done and step < max_steps:
            logger.info(f"\n--- Step {step + 1}/{max_steps} ---")

            # Get action from agent
            action = await agent.act(observation)
            action_type = action.get("type", "unknown")
            thought = action.get("thought", "")

            logger.info(f"Thought: {thought[:150]}...")
            logger.info(f"Action: {action_type}")

            # Execute action in sandbox
            observation = await execute_action(sandbox, action)

            # Record step
            traj_step = trajectory.add_step(
                observation=observation,
                action=action,
                thought=thought,
            )

            # Compute rewards
            test_reward = 0.0
            visual_reward = 0.0

            if action_type == "submit":
                # Run tests
                passed, test_output = await sandbox.run_tests()
                test_reward = 1.0 if passed else 0.0
                observation["test_result"] = test_output
                logger.info(f"Tests {'PASSED' if passed else 'FAILED'}")

                # Visual reward (if CDP available)
                if cdp_connected:
                    try:
                        # Navigate to app
                        url = await sandbox.get_container_url()
                        await cdp.navigate(url)
                        screenshot = await cdp.capture_screenshot()
                        # TODO: Compare with gold screenshot
                        visual_reward = 0.5  # Placeholder
                    except Exception as e:
                        logger.warning(f"Visual reward failed: {e}")

                done = True

            trajectory.add_reward(
                step_index=step,
                test_reward=test_reward,
                visual_reward=visual_reward,
                composite_reward=(test_reward + visual_reward) / 2,
            )

            step += 1

        # Complete trajectory
        trajectory.complete(success=trajectory.final_test_reward > 0.5)
        stats["success"] = trajectory.success
        stats["total_steps"] = trajectory.total_steps

    except Exception as e:
        logger.error(f"Task failed: {e}")
        stats["error"] = str(e)
        trajectory.complete(success=False, error=str(e))

    finally:
        # Cleanup
        if sandbox:
            # Save the diff before stopping
            try:
                diff = await sandbox.get_diff()
                if diff:
                    (run_dir / "changes.diff").write_text(diff)
            except Exception:
                pass
            await sandbox.stop()

        if cdp.ws:
            await cdp.close()

    # Save outputs
    trajectory.save(str(run_dir / "trajectory.json"))
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=2, default=str))

    logger.info(f"\nOutputs saved to: {run_dir}")
    logger.info(f"Success: {stats['success']}")

    return stats


async def execute_action(sandbox: SWEBenchSandbox, action: dict) -> dict:
    """Execute an action in the sandbox and return observation."""
    action_type = action.get("type", "unknown")

    if action_type == "search":
        query = action.get("query", "")
        matches = await sandbox.search_code(query)
        return {"search_results": matches}

    elif action_type == "read":
        path = action.get("path", "")
        content = await sandbox.read_file(path)
        if content:
            return {"file_content": content, "path": path}
        return {"error": f"File not found: {path}"}

    elif action_type == "edit":
        path = action.get("path", "")
        content = action.get("content", "")
        success = await sandbox.write_file(path, content)
        if success:
            return {"success": True, "message": f"Updated {path}"}
        return {"error": f"Failed to write: {path}"}

    elif action_type == "exec":
        command = action.get("command", "")
        result = await sandbox.exec(command)
        return {
            "exec_result": result.output,
            "exit_code": result.exit_code,
        }

    elif action_type == "submit":
        return {"submitted": True}

    else:
        return {"error": f"Unknown action type: {action_type}"}


async def collect_trajectories(
    task_ids: list,
    config: Config,
    output_dir: Path,
):
    """Collect trajectories for multiple tasks."""
    results = []

    for i, task_id in enumerate(task_ids):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Task {i + 1}/{len(task_ids)}: {task_id}")
        logger.info(f"{'=' * 60}")

        stats = await run_single_task(task_id, config, output_dir)
        results.append(stats)

        # Save aggregate results
        summary = {
            "total_tasks": len(task_ids),
            "completed": i + 1,
            "successful": sum(1 for r in results if r.get("success")),
            "failed": sum(1 for r in results if r.get("error")),
            "results": results,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    return results


def main():
    parser = argparse.ArgumentParser(description="SWE-RL Agent")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run single task
    run_parser = subparsers.add_parser("run", help="Run agent on a single task")
    run_parser.add_argument("instance_id", help="SWE-bench instance ID")
    run_parser.add_argument("--config", "-c", help="Path to config file")
    run_parser.add_argument("--force", action="store_true", help="Force rebuild task image")

    # Collect trajectories
    collect_parser = subparsers.add_parser(
        "collect", help="Collect trajectories for multiple tasks"
    )
    collect_parser.add_argument("--tasks", "-t", nargs="+", help="Task instance IDs")
    collect_parser.add_argument("--repo", "-r", help="Run all tasks from a repository")
    collect_parser.add_argument("--limit", "-n", type=int, default=10, help="Max tasks to run")
    collect_parser.add_argument("--config", "-c", help="Path to config file")

    # List tasks
    list_parser = subparsers.add_parser("list", help="List available tasks")
    list_parser.add_argument("--repo", "-r", help="Filter by repository")

    # Test connection
    test_parser = subparsers.add_parser("test", help="Test connections")

    args = parser.parse_args()

    # Load config
    config_path = getattr(args, "config", None)
    config = load_config(config_path)

    # Output directory
    output_dir = Path(os.getenv("OUTPUT_DIR", "output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.command == "run":
        asyncio.run(run_single_task(args.instance_id, config, output_dir, force_rebuild=args.force))

    elif args.command == "collect":
        loader = SWEBenchMultimodalLoader()

        if args.tasks:
            task_ids = args.tasks
        elif args.repo:
            tasks = loader.get_tasks_by_repo(args.repo)
            task_ids = [t.instance_id for t in tasks[: args.limit]]
        else:
            # Random sample
            import random

            all_ids = [t.instance_id for t in loader.iter_tasks()]
            task_ids = random.sample(all_ids, min(args.limit, len(all_ids)))

        asyncio.run(collect_trajectories(task_ids, config, output_dir))

    elif args.command == "list":
        loader = SWEBenchMultimodalLoader()
        if args.repo:
            tasks = loader.get_tasks_by_repo(args.repo)
            for t in tasks:
                print(t.instance_id)
        else:
            print("Repositories:")
            for repo in loader.list_repos():
                count = len(loader.get_tasks_by_repo(repo))
                print(f"  {repo}: {count} tasks")

    elif args.command == "test":

        async def test_connections():
            print("Testing connections...")

            # Test CDP
            cdp = CDPClient(ws_url=config.cdp.url)
            try:
                if await cdp.wait_for_ready(timeout=5):
                    await cdp.connect()
                    print(f"✓ CDP connected: {config.cdp.url}")
                    await cdp.close()
                else:
                    print(f"✗ CDP not ready: {config.cdp.url}")
            except Exception as e:
                print(f"✗ CDP failed: {e}")

            # Test Docker
            try:
                import docker

                client = docker.from_env()
                client.ping()
                print("✓ Docker connected")
            except Exception as e:
                print(f"✗ Docker failed: {e}")

            # Test task loading
            try:
                loader = SWEBenchMultimodalLoader()
                print(f"✓ Tasks loaded: {len(loader)} tasks from {len(loader.list_repos())} repos")
            except Exception as e:
                print(f"✗ Task loading failed: {e}")

        asyncio.run(test_connections())

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
