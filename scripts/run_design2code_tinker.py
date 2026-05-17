#!/usr/bin/env python3
"""
Run Design2Code tasks with Tinker RL training.

This script runs INSIDE the griddly-ray-worker-tinker container, not on the host.
Use scripts/run_design2code_tinker.sh to start it properly.

Usage (inside container):
    python scripts/run_design2code_tinker.py --instance-id design2code_0000 --policy stub
    python scripts/run_design2code_tinker.py --task-dir /path/to/tasks --limit 10
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def _should_prefetch_ground_truth() -> bool:
    if os.environ.get("W8RL_D2C_GROUND_TRUTH", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return False
    value = os.environ.get("W8RL_D2C_PREFETCH", "1").strip().lower()
    return value in ("1", "true", "yes", "on")


def _prefetch_ground_truth(reference_image: str) -> None:
    """
    Preload ground-truth dependencies (CLIP, OCR) to avoid first-step stalls.
    """
    try:
        from w8_rl.rewards.ground_truth import (
            compute_block_match,
            compute_clip_similarity,
            compute_color_match,
            compute_ssim,
            compute_text_match,
        )
    except Exception as e:
        logger.warning(f"Skipping ground-truth prefetch (import failed): {e}")
        return

    logger.info("Prefetching ground-truth dependencies (CLIP/OCR)...")
    try:
        compute_clip_similarity(reference_image, reference_image)
        compute_text_match(reference_image, reference_image)
        compute_ssim(reference_image, reference_image)
        compute_block_match(reference_image, reference_image)
        compute_color_match(reference_image, reference_image)
        logger.info("Ground-truth prefetch complete")
    except Exception as e:
        logger.warning(f"Ground-truth prefetch failed: {e}")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run Design2Code tasks with Tinker RL training",
    )

    # Task selection
    parser.add_argument(
        "--instance-id",
        type=str,
        default=None,
        help="Single task instance ID (e.g., design2code_0000)",
    )
    parser.add_argument(
        "--task-dir",
        type=str,
        default=None,
        help="Directory containing task subdirectories",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of tasks to run",
    )

    # Model configuration
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model name for Tinker",
    )
    parser.add_argument(
        "--tokenizer-model",
        type=str,
        default=None,
        help=(
            "Optional tokenizer model name. Use this when --model is a "
            "tinker:// sampler path that transformers cannot load."
        ),
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=["tinker", "stub"],
        default="tinker",
        help="Policy to use (tinker=real API, stub=mock for testing)",
    )

    # Training configuration
    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
        help="GRPO group size (rollouts per task)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Tasks per batch",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Max tokens for action generation",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Global token budget across the run (stop when exceeded)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes (training iterations)",
    )

    # Output configuration
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Output directory for results",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't actually run training, just validate setup",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args()


async def run_single_task(
    task_payload: Dict[str, Any],
    policy: Any,
    renderer: "W8RLRenderer",
    max_tokens: int,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Run a single Design2Code task with Tinker.

    Args:
        task_payload: Task configuration
        policy: Tinker policy or stub
        renderer: W8RLRenderer for token conversion
        max_tokens: Max tokens for generation
        dry_run: If True, skip actual execution

    Returns:
        Dict with task results
    """
    from w8_rl.tinker import TinkerEnvAdapter, W8RLEnvGroupBuilder

    task_id = task_payload.get("instance_id", "unknown")
    logger.info(f"Running task: {task_id}")

    if dry_run:
        return {
            "task_id": task_id,
            "status": "dry_run",
            "reward": 0.0,
        }

    # Create environment
    builder = W8RLEnvGroupBuilder(
        task_id=task_id,
        task_payload=task_payload,
        renderer=renderer,
        group_size=1,  # Single rollout for now
        max_tokens=max_tokens,
    )

    envs = builder.make_envs()
    env = envs[0]

    try:
        # Initialize episode
        obs, stop_condition = await env.initial_observation()

        # Get action from policy
        if hasattr(policy, "sample_async"):
            results = await policy.sample_async([obs], max_tokens=max_tokens)
            tokens = results[0]["tokens"]
        elif hasattr(policy, "sample"):
            results = policy.sample([obs], max_tokens=max_tokens)
            tokens = results[0]["tokens"]
        else:
            results = policy.sample([obs])
            tokens = results[0]["tokens"]

        # Execute action
        step_result = await env.step(tokens)
        num_tokens = len(tokens) if isinstance(tokens, list) else 0

        result = {
            "task_id": task_id,
            "status": "completed",
            "reward": step_result.reward,
            "episode_done": step_result.episode_done,
            "metrics": step_result.metrics,
            "logs": step_result.logs,
            "num_tokens": num_tokens,
        }

        logger.info(f"Task {task_id} completed: reward={step_result.reward}")
        return result

    except Exception as e:
        logger.error(f"Task {task_id} failed: {e}")
        return {
            "task_id": task_id,
            "status": "error",
            "error": str(e),
            "reward": 0.0,
        }

    finally:
        await env.close()


async def run_training(args: argparse.Namespace) -> None:
    """
    Main training loop.

    Args:
        args: Parsed command line arguments
    """
    from w8_rl.tinker import (
        W8RLRenderer,
        W8RLRLDataset,
        load_design2code_tasks,
        load_tokenizer,
        StubPolicy,
        MockTinkerClient,
        init_ray_if_needed,
    )

    # Initialize Ray if needed
    ray_address = os.environ.get("RAY_ADDRESS")
    init_ray_if_needed(address=ray_address)
    logger.info(f"Ray initialized (address={ray_address})")

    # Load tokenizer
    logger.info(f"Loading tokenizer: {args.model}")
    try:
        tokenizer = load_tokenizer(args.model)
    except Exception as e:
        if args.tokenizer_model:
            logger.warning(
                f"Failed to load tokenizer from model '{args.model}': {e}. "
                f"Falling back to tokenizer model '{args.tokenizer_model}'."
            )
            try:
                tokenizer = load_tokenizer(args.tokenizer_model)
            except Exception as e2:
                logger.warning(
                    f"Fallback tokenizer load also failed: {e2}, using None"
                )
                tokenizer = None
        else:
            logger.warning(f"Failed to load tokenizer: {e}, using None")
            tokenizer = None

    # Create renderer
    renderer = W8RLRenderer(tokenizer=tokenizer)

    # Create policy
    if args.policy == "stub":
        logger.info("Using stub policy (mock responses)")
        policy = StubPolicy(tokenizer=tokenizer)
    else:
        logger.info("Using Tinker API")
        try:
            from w8_rl.tinker import get_tinker_client
            policy = get_tinker_client(args.model)
        except Exception as e:
            logger.error(f"Failed to create Tinker client: {e}")
            logger.info("Falling back to mock client")
            policy = MockTinkerClient(model_name=args.model)

    # Load tasks
    tasks: List[Dict[str, Any]] = []

    if args.instance_id:
        # Single task mode (load full payload via TaskExecutor)
        logger.info(f"Single task mode: {args.instance_id}")
        from w8_rl.tasks.executor import TaskExecutor
        from w8_rl.tinker.types import TaskPayload

        spec = TaskExecutor().load_task(args.instance_id)
        if not spec.reference_image:
            raise RuntimeError(
                f"Design2Code task missing reference image: {args.instance_id}"
            )

        task_payload = TaskPayload(
            task_type="design2code",
            instance_id=spec.instance_id,
            problem_statement=spec.problem_statement,
            reference_image=str(spec.reference_image),
            reference_html=str(spec.task_dir / "reference.html")
            if (spec.task_dir / "reference.html").exists()
            else "",
            task_dir=str(spec.task_dir),
            max_steps=1,
        )
        tasks.append(task_payload.to_dict())
    elif args.task_dir:
        # Directory mode
        logger.info(f"Loading tasks from: {args.task_dir}")
        tasks = load_design2code_tasks(args.task_dir, limit=args.limit)
    else:
        logger.error("Either --instance-id or --task-dir is required")
        sys.exit(1)

    if not tasks:
        logger.error("No tasks to run")
        sys.exit(1)

    logger.info(f"Loaded {len(tasks)} tasks")

    # Prefetch ground-truth dependencies (CLIP/OCR) to avoid timeouts on first step
    if _should_prefetch_ground_truth():
        ref_image = tasks[0].get("reference_image")
        if ref_image:
            _prefetch_ground_truth(ref_image)
        else:
            logger.warning("No reference_image found for prefetch")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run training loop
    all_results = []
    start_time = datetime.now()
    total_tokens_used = 0
    budget_exhausted = False

    for episode in range(args.episodes):
        logger.info(f"Episode {episode + 1}/{args.episodes}")

        for i, task in enumerate(tasks):
            if args.max_total_tokens is not None and total_tokens_used >= args.max_total_tokens:
                logger.warning(
                    "Max total tokens budget reached (%s). Stopping run.",
                    args.max_total_tokens,
                )
                budget_exhausted = True
                break

            result = await run_single_task(
                task_payload=task,
                policy=policy,
                renderer=renderer,
                max_tokens=args.max_tokens,
                dry_run=args.dry_run,
            )
            result["episode"] = episode
            all_results.append(result)
            total_tokens_used += int(result.get("num_tokens", 0))

            # Save incremental results
            results_file = output_dir / "tinker_results.jsonl"
            with open(results_file, "a") as f:
                f.write(json.dumps(result) + "\n")

            if args.max_total_tokens is not None and total_tokens_used >= args.max_total_tokens:
                logger.warning(
                    "Max total tokens budget reached (%s). Stopping run.",
                    args.max_total_tokens,
                )
                budget_exhausted = True
                break

        if budget_exhausted:
            break

    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    completed = sum(1 for r in all_results if r["status"] == "completed")
    errors = sum(1 for r in all_results if r["status"] == "error")
    total_reward = sum(r.get("reward", 0) for r in all_results)

    summary = {
        "total_tasks": len(all_results),
        "completed": completed,
        "errors": errors,
        "total_reward": total_reward,
        "avg_reward": total_reward / completed if completed > 0 else 0,
        "duration_s": duration,
        "episodes": args.episodes,
        "total_tokens": total_tokens_used,
        "max_total_tokens": args.max_total_tokens,
    }

    logger.info(f"Training complete: {summary}")

    # Save summary
    summary_file = output_dir / "tinker_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Results saved to {output_dir}")


def main() -> None:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate environment
    if args.policy == "tinker" and not os.environ.get("TINKER_API_KEY"):
        logger.error("TINKER_API_KEY environment variable required for tinker policy")
        logger.info("Use --policy stub to test without API key")
        sys.exit(1)

    # Run async training loop
    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
