#!/usr/bin/env python3
"""
Train Design2Code with Tinker RL using GRPO.

This script performs ACTUAL RL TRAINING with gradient updates using Tinker's
GRPO-style training loop:
  1. Sample: Generate group_size responses per task
  2. Execute: Run actions in environment, get rewards
  3. Advantage: Compute per-group relative advantages (GRPO centering)
  4. Train: forward_backward + optim_step

This differs from run_design2code_tinker.py which only does rollouts without
gradient updates.

Based on DeepCoder recipe from Tinker Cookbook:
- Model: Qwen/Qwen3-4B-Instruct-2507
- learning_rate: 4e-5
- lora_rank: 32
- group_size: 8 (GRPO K)
- groups_per_batch: 128

Usage (inside container):
    python scripts/train_design2code_tinker.py \
        --task-dir tasks \
        --limit 12 \
        --group-size 8 \
        --groups-per-batch 4 \
        --num-steps 10 \
        --learning-rate 4e-5

CRITICAL: This script runs INSIDE the ray-worker container.
Use scripts/train_design2code_tinker.sh to start it properly.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Design2Code with Tinker RL using GRPO",
    )

    # Task selection
    parser.add_argument(
        "--task-dir",
        type=str,
        required=True,
        help="Directory containing task subdirectories",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of tasks to use from task-dir",
    )

    # Model configuration
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Model name for Tinker (default: DeepCoder recipe)",
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=["tinker", "stub"],
        default="tinker",
        help="Policy to use (tinker=real API, stub=mock for testing)",
    )

    # GRPO hyperparameters (DeepCoder recipe defaults)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=4e-5,
        help="Learning rate (critical hyperparam, default: 4e-5)",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="LoRA rank for parameter-efficient training",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=8,
        help="GRPO K: rollouts per task (default: 8)",
    )
    parser.add_argument(
        "--groups-per-batch",
        type=int,
        default=4,
        help="Tasks per training step (default: 4, DeepCoder uses 128)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=24576,
        help="Max generation tokens (default: 24576)",
    )

    # Training loop
    parser.add_argument(
        "--num-steps",
        type=int,
        default=100,
        help="Number of training steps",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Global token budget (stop when exceeded)",
    )
    parser.add_argument(
        "--normalize-advantages",
        action="store_true",
        default=True,
        help="Normalize advantages by std dev within group",
    )
    parser.add_argument(
        "--no-normalize-advantages",
        dest="normalize_advantages",
        action="store_false",
        help="Disable advantage normalization",
    )
    parser.add_argument(
        "--rollout-timeout",
        type=float,
        default=300.0,
        help="Timeout in seconds per rollout operation (default: 300s / 5 min)",
    )

    # Output configuration
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/tinker_train",
        help="Output directory for results and checkpoints",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save checkpoint every N steps",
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


async def run_group_rollouts(
    builder: "W8RLEnvGroupBuilder",
    policy: Any,
    max_tokens: int,
    rollout_timeout: float = 300.0,  # 5 minute timeout per rollout
) -> List["Trajectory"]:
    """
    Run rollouts for a single task group.

    Creates group_size environments and runs each to completion.

    Args:
        builder: EnvGroupBuilder for the task.
        policy: Tinker sampling policy.
        max_tokens: Max tokens for generation.
        rollout_timeout: Timeout in seconds for each rollout (default: 300s).

    Returns:
        List of trajectories (one per environment in group).
    """
    from w8_rl.tinker.types import Trajectory, Transition, TokensWithLogprobs

    envs = builder.make_envs()
    trajectories = []

    for i, env in enumerate(envs):
        try:
            # Initialize episode with timeout
            obs, stop_condition = await asyncio.wait_for(
                env.initial_observation(),
                timeout=rollout_timeout,
            )

            # Collect transitions
            transitions = []
            done = False
            step_count = 0

            while not done:
                # Sample action from policy with timeout
                if hasattr(policy, "sample_async"):
                    results = await asyncio.wait_for(
                        policy.sample_async([obs], max_tokens=max_tokens),
                        timeout=rollout_timeout,
                    )
                elif hasattr(policy, "sample"):
                    results = await asyncio.wait_for(
                        asyncio.to_thread(policy.sample, [obs], max_tokens=max_tokens),
                        timeout=rollout_timeout,
                    )
                else:
                    results = policy.sample([obs])

                tokens = results[0]["tokens"]
                logprobs = results[0].get("logprobs", [0.0] * len(tokens))

                # Execute action with timeout
                step_result = await asyncio.wait_for(
                    env.step(tokens),
                    timeout=rollout_timeout,
                )

                # Record transition
                transition = Transition(
                    ob=obs,
                    ac=TokensWithLogprobs(tokens=tokens, logprobs=logprobs),
                    reward=step_result.reward,
                    episode_done=step_result.episode_done,
                    metrics=step_result.metrics,
                    logs=step_result.logs,
                )
                transitions.append(transition)

                # Update state
                obs = step_result.next_observation
                done = step_result.episode_done
                step_count += 1

                # Safety: prevent infinite loops
                if step_count >= 10:
                    logger.warning(f"Task {builder.task_id}: force-stopping after {step_count} steps")
                    break

            # Complete trajectory
            trajectory = Trajectory(
                transitions=transitions,
                final_ob=obs,
            )
            trajectories.append(trajectory)

            logger.debug(
                f"Task {builder.task_id} env {i}: {len(transitions)} steps, "
                f"reward={sum(t.reward for t in transitions):.4f}"
            )

        except asyncio.TimeoutError:
            logger.error(f"Task {builder.task_id} env {i} timed out after {rollout_timeout}s")
            # Create empty trajectory to maintain group size
            trajectories.append(Trajectory(transitions=[], final_ob=None))
        except Exception as e:
            logger.error(f"Task {builder.task_id} env {i} failed: {e}")
            # Create empty trajectory to maintain group size
            trajectories.append(Trajectory(transitions=[], final_ob=None))

        finally:
            await env.close()

    return trajectories


async def train_step(
    batch_builders: List["W8RLEnvGroupBuilder"],
    policy: Any,
    training_client: "TinkerTrainingClient",
    max_tokens: int,
    learning_rate: float,
    normalize_advantages: bool = True,
    rollout_timeout: float = 300.0,
) -> Dict[str, Any]:
    """
    Execute one training step (GRPO).

    1. Run rollouts for all groups in batch
    2. Compute per-group advantages
    3. Assemble training data
    4. forward_backward + optim_step

    Args:
        batch_builders: List of EnvGroupBuilders (one per task).
        policy: Tinker sampling policy.
        training_client: Training client for gradient updates.
        max_tokens: Max tokens for generation.
        learning_rate: Learning rate for optimizer.
        normalize_advantages: Whether to normalize advantages.
        rollout_timeout: Timeout per rollout operation in seconds.

    Returns:
        Dict with training metrics.
    """
    from w8_rl.tinker.training import (
        AdamParams,
        compute_group_advantages,
        assemble_training_data,
        compute_training_metrics,
    )

    step_start = datetime.now()

    # 1. Run rollouts for all groups
    all_trajectories = []
    trajectory_groups = []
    task_ids = []

    for builder in batch_builders:
        logger.info(f"Running rollouts for task: {builder.task_id}")
        trajectories = await run_group_rollouts(
            builder, policy, max_tokens, rollout_timeout=rollout_timeout
        )
        trajectory_groups.append(trajectories)
        all_trajectories.extend(trajectories)
        task_ids.extend([builder.task_id] * len(trajectories))

    logger.info(f"Collected {len(all_trajectories)} trajectories from {len(batch_builders)} tasks")

    # 2. Compute per-group advantages (GRPO centering)
    group_advantages = compute_group_advantages(
        trajectory_groups,
        normalize=normalize_advantages,
    )

    # Flatten advantages
    all_advantages = []
    for group_advs in group_advantages:
        all_advantages.extend(group_advs)

    # 3. Assemble training data
    datums = assemble_training_data(
        all_trajectories,
        all_advantages,
        task_ids=task_ids,
    )

    if not datums:
        logger.warning("No valid training data, skipping step")
        return {"skipped": True}

    # 4. Forward-backward
    logger.info(f"Running forward_backward with {len(datums)} datums")
    fwd_bwd_result = await training_client.forward_backward_async(
        datums,
        loss_fn="importance_sampling",
    )

    # 5. Optimizer step
    logger.info("Running optim_step")
    optim_result = await training_client.optim_step_async(
        AdamParams(lr=learning_rate)
    )

    # Compute metrics
    step_metrics = compute_training_metrics(datums, all_trajectories)
    # NOTE: Tinker SDK returns loss/grad_norm in optim_step() response, not forward_backward()
    # Check optim_result first, fall back to fwd_bwd_result for mock client compatibility
    step_metrics.update({
        "loss": optim_result.get("loss", fwd_bwd_result.get("loss", 0.0)),
        "grad_norm": optim_result.get("grad_norm", fwd_bwd_result.get("grad_norm", 0.0)),
        "step": optim_result.get("step", 0),
        "lr": learning_rate,
        "step_time_s": (datetime.now() - step_start).total_seconds(),
        "num_groups": len(batch_builders),
        "num_trajectories": len(all_trajectories),
    })

    logger.info(
        f"Step {step_metrics['step']}: loss={step_metrics['loss']:.4f}, "
        f"reward/mean={step_metrics['reward/mean']:.4f}, "
        f"grad_norm={step_metrics['grad_norm']:.4f}"
    )

    return step_metrics


async def run_training(args: argparse.Namespace) -> None:
    """
    Main training loop.

    Args:
        args: Parsed command line arguments.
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
    from w8_rl.tinker.training import (
        TinkerTrainingClient,
        MockTrainingClient,
    )

    # Initialize Ray
    ray_address = os.environ.get("RAY_ADDRESS")
    init_ray_if_needed(address=ray_address)
    logger.info(f"Ray initialized (address={ray_address})")

    # Load tokenizer
    logger.info(f"Loading tokenizer: {args.model}")
    try:
        tokenizer = load_tokenizer(args.model)
    except Exception as e:
        logger.warning(f"Failed to load tokenizer: {e}, using None")
        tokenizer = None

    # Create renderer
    renderer = W8RLRenderer(tokenizer=tokenizer)

    # Create sampling policy
    if args.policy == "stub":
        logger.info("Using stub policy (mock responses)")
        policy = StubPolicy(tokenizer=tokenizer)
    else:
        logger.info("Using Tinker API for sampling")
        try:
            from w8_rl.tinker import get_tinker_client
            policy = get_tinker_client(args.model)
        except Exception as e:
            logger.error(f"Failed to create Tinker client: {e}")
            logger.info("Falling back to mock client")
            policy = MockTinkerClient(model_name=args.model)

    # Create training client
    allow_mock = args.policy == "stub" or os.environ.get("W8RL_TINKER_ALLOW_MOCK_TRAINING", "0") == "1"
    if args.policy == "stub":
        logger.info("Using mock training client (stub policy)")
        training_client = TinkerTrainingClient(
            service_client=None,
            model_name=args.model,
            lora_rank=args.lora_rank,
            allow_mock=True,
        )
    else:
        logger.info("Using Tinker API for training")
        try:
            import tinker
            service = tinker.ServiceClient(api_key=os.environ.get("TINKER_API_KEY"))
            training_client = TinkerTrainingClient(
                service_client=service,
                model_name=args.model,
                lora_rank=args.lora_rank,
                allow_mock=allow_mock,
            )
        except Exception as e:
            logger.error(f"Failed to create Tinker training client: {e}")
            if allow_mock:
                logger.info("Falling back to mock training client")
                training_client = TinkerTrainingClient(
                    service_client=None,
                    model_name=args.model,
                    lora_rank=args.lora_rank,
                    allow_mock=True,
                )
            else:
                raise

    trained_model_id: str | None = None
    trained_sampler_path: str | None = None

    # Validate training capability
    if args.policy == "tinker" and not allow_mock:
        try:
            await training_client.ensure_training_client_async()
            trained_model_id = await training_client.get_training_model_id_async()
        except Exception as e:
            logger.error(f"Tinker training API unavailable: {e}")
            raise RuntimeError(
                "Tinker SDK does not expose a training API. "
                "Set W8RL_TINKER_ALLOW_MOCK_TRAINING=1 to run mock training."
            ) from e
    elif allow_mock:
        # Even for mock training, persist a model id for consistent outputs.
        trained_model_id = await training_client.get_training_model_id_async()

    # Load tasks
    logger.info(f"Loading tasks from: {args.task_dir}")
    tasks = load_design2code_tasks(args.task_dir, limit=args.limit)

    if not tasks:
        logger.error("No tasks to train on")
        sys.exit(1)

    logger.info(f"Loaded {len(tasks)} tasks")

    # Create dataset
    dataset = W8RLRLDataset(
        tasks=tasks,
        renderer=renderer,
        group_size=args.group_size,
        batch_size=args.groups_per_batch,
        max_tokens=args.max_tokens,
        shuffle=True,
    )

    logger.info(
        f"Dataset: {len(dataset)} batches, "
        f"group_size={args.group_size}, batch_size={args.groups_per_batch}"
    )

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Metrics file
    metrics_file = output_dir / "metrics.jsonl"

    # Training loop
    all_metrics = []
    start_time = datetime.now()
    total_tokens = 0
    budget_exhausted = False

    for step in range(args.num_steps):
        if args.dry_run:
            logger.info(f"[DRY RUN] Step {step + 1}/{args.num_steps}")
            continue

        logger.info(f"=== Training Step {step + 1}/{args.num_steps} ===")

        # Get batch (with wraparound)
        batch_builders = dataset.get_batch(step)

        if not batch_builders:
            logger.warning(f"Step {step}: empty batch, skipping")
            continue

        # Check token budget
        if args.max_total_tokens and total_tokens >= args.max_total_tokens:
            logger.warning(f"Token budget exhausted ({total_tokens} >= {args.max_total_tokens})")
            budget_exhausted = True
            break

        # Run training step
        try:
            step_metrics = await train_step(
                batch_builders=batch_builders,
                policy=policy,
                training_client=training_client,
                max_tokens=args.max_tokens,
                learning_rate=args.learning_rate,
                normalize_advantages=args.normalize_advantages,
                rollout_timeout=args.rollout_timeout,
            )

            if step_metrics.get("skipped"):
                continue

            # Track tokens
            total_tokens += step_metrics.get("tokens/total", 0)
            step_metrics["total_tokens"] = total_tokens

            all_metrics.append(step_metrics)

            # Save metrics incrementally
            with open(metrics_file, "a") as f:
                f.write(json.dumps(step_metrics) + "\n")

            # Checkpoint
            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                logger.info(f"Checkpoint at step {step + 1}")
                # TODO: Save model checkpoint via training_client

        except Exception as e:
            logger.error(f"Step {step + 1} failed: {e}")
            import traceback
            traceback.print_exc()
            continue

        # Check budget again after step
        if args.max_total_tokens and total_tokens >= args.max_total_tokens:
            logger.warning(f"Token budget exhausted after step")
            budget_exhausted = True
            break

    # Training summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    # Export sampler weights so the trained model can be evaluated.
    if not args.dry_run:
        export_name = f"w8rl-d2c-{int(time.time())}"
        trained_sampler_path = await training_client.save_weights_for_sampler_async(export_name)

    summary = {
        "num_steps": len(all_metrics),
        "total_tokens": total_tokens,
        "duration_s": duration,
        "budget_exhausted": budget_exhausted,
        "trained_model_id": trained_model_id,
        "trained_sampler_path": trained_sampler_path,
        "config": {
            "model": args.model,
            "learning_rate": args.learning_rate,
            "lora_rank": args.lora_rank,
            "group_size": args.group_size,
            "groups_per_batch": args.groups_per_batch,
            "max_tokens": args.max_tokens,
        },
    }

    if all_metrics:
        summary["final_metrics"] = {
            "loss": all_metrics[-1].get("loss", 0.0),
            "reward_mean": all_metrics[-1].get("reward/mean", 0.0),
            "reward_correct": all_metrics[-1].get("reward/correct", 0.0),
        }
        summary["avg_metrics"] = {
            "loss": sum(m.get("loss", 0) for m in all_metrics) / len(all_metrics),
            "reward_mean": sum(m.get("reward/mean", 0) for m in all_metrics) / len(all_metrics),
        }

    logger.info(f"Training complete: {summary}")

    # Save summary
    summary_file = output_dir / "training_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    # Persist the trained model id explicitly for evaluation scripts.
    if trained_model_id:
        model_id_file = output_dir / "trained_model_id.txt"
        model_id_file.write_text(trained_model_id + "\n", encoding="utf-8")
        logger.info(f"Trained model id saved to {model_id_file}")
    else:
        logger.error(
            "Training completed but no trained_model_id was captured. "
            "Evaluation against the trained model will not be possible."
        )

    if trained_sampler_path:
        sampler_path_file = output_dir / "trained_sampler_path.txt"
        sampler_path_file.write_text(trained_sampler_path + "\n", encoding="utf-8")
        logger.info(f"Trained sampler path saved to {sampler_path_file}")
    else:
        logger.error(
            "Training completed but no trained_sampler_path was captured. "
            "Sampling from the trained weights will not be possible."
        )

    logger.info(f"Results saved to {output_dir}")


def main() -> None:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate environment
    if args.policy == "tinker" and not os.environ.get("TINKER_API_KEY"):
        logger.error("TINKER_API_KEY environment variable required for --policy tinker")
        logger.info("Use --policy stub to test without API key")
        sys.exit(1)

    # Run training
    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
