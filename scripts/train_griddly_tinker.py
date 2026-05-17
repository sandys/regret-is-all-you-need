#!/usr/bin/env python3
"""
Train Griddly games with Tinker RL using GRPO.

This is a UNIVERSAL training engine that adapts to any Griddly task by
reading its YAML rules. It performs ACTUAL RL TRAINING with gradient updates.

Flow:
  1. Sample: Generate reasoning traces and actions for K parallel games.
  2. Execute: Run moves in the Android emulator, collect rewards.
  3. Advantage: Compute relative advantages (GRPO centering).
  4. Train: Update model weights via Tinker.

Usage (inside container):
    python scripts/train_griddly_tinker.py \
        --task-dir tasks \
        --group-size 8 \
        --learning-rate 4e-5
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
logger = logging.getLogger("GriddlyUniversalTrainer")


def load_regret_task_order(regret_task_set: str) -> List[str]:
    """Load trainable task IDs from a regret_scores.json file, preserving file order."""
    path = Path(regret_task_set)
    if not path.exists():
        raise FileNotFoundError(f"Regret task set not found: {path}")

    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError(f"Regret task set must contain a top-level results list: {path}")

    task_ids: List[str] = []
    skipped = 0
    for item in data["results"]:
        if not isinstance(item, dict):
            skipped += 1
            continue
        task_id = item.get("task_id")
        if not task_id:
            skipped += 1
            continue
        if item.get("discarded") or item.get("learnability") is None:
            skipped += 1
            continue
        task_ids.append(str(task_id))

    if skipped:
        logger.info(f"Skipped {skipped} non-trainable regret task-set row(s)")
    if not task_ids:
        raise ValueError(f"No trainable task IDs found in regret task set: {path}")
    return task_ids


def select_tasks_in_order(
    tasks: List[Dict[str, Any]],
    ordered_task_ids: List[str],
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Select loaded tasks in the exact order requested by a task ID list."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for task in tasks:
        for key in (task.get("instance_id"), task.get("task_id")):
            if key:
                by_id[str(key)] = task

    selected: List[Dict[str, Any]] = []
    missing: List[str] = []
    for task_id in ordered_task_ids:
        task = by_id.get(task_id)
        if task is None:
            missing.append(task_id)
            continue
        selected.append(task)
    return selected, missing


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Universal Griddly Training Engine with GRPO",
    )

    # Task selection
    parser.add_argument(
        "--task-dir",
        type=str,
        default="tasks",
        help="Directory containing task subdirectories",
    )
    parser.add_argument(
        "--task-id",
        type=str,
        default=None,
        help="Specific task ID to train on (e.g., griddly_sokoban)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of tasks to use",
    )
    parser.add_argument(
        "--regret-task-set",
        type=str,
        default=None,
        help=(
            "Path to regret_score/<model>/regret_scores.json. "
            "Trainable tasks are loaded from its results list in file order."
        ),
    )

    # Model configuration
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Model name for Tinker",
    )
    parser.add_argument(
        "--policy",
        type=str,
        choices=["tinker", "stub"],
        default="tinker",
        help="Policy to use",
    )

    # GRPO hyperparameters
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=4e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=32,
        help="LoRA rank",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=2,
        help="GRPO K: rollouts per task",
    )
    parser.add_argument(
        "--groups-per-batch",
        type=int,
        default=1,
        help="Tasks per training step",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Max generation tokens per step",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Max game steps per episode",
    )

    # Training loop
    parser.add_argument(
        "--num-steps",
        type=int,
        default=50,
        help="Number of training steps (ignored if using curriculum)",
    )
    parser.add_argument(
        "--rollout-timeout",
        type=float,
        default=600.0,
        help="Timeout per rollout",
    )
    
    # Curriculum learning
    parser.add_argument(
        "--curriculum",
        type=str,
        choices=["single_progressive", "multi_level_locked", "full", "random", "none"],
        default="none",
        help="Curriculum mode: single_progressive (1 game, level-by-level), "
             "multi_level_locked (N games, same level each stage), "
             "full (all games x all levels), random (baseline), none (no curriculum)",
    )
    parser.add_argument(
        "--iterations-per-stage",
        type=int,
        default=5,
        help="Training iterations per curriculum stage",
    )
    parser.add_argument(
        "--max-levels",
        type=int,
        default=5,
        help="Maximum number of levels per game for curriculum",
    )
    parser.add_argument(
        "--lr-decay",
        type=float,
        default=0.95,
        help="Learning rate decay factor per stage",
    )
    parser.add_argument(
        "--max-steps-increase",
        type=int,
        default=10,
        help="Increase max episode steps by this amount each stage",
    )

    # Output configuration
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/griddly_train",
        help="Output directory",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--shuffle-tasks",
        action="store_true",
        help="Shuffle tasks before training",
    )

    return parser.parse_args()


async def run_group_rollouts(
    builder: "W8RLEnvGroupBuilder",
    policy: Any,
    max_tokens: int,
    max_game_steps: int,
    rollout_timeout: float = 600.0,
) -> List["Trajectory"]:
    """Run parallel game instances for a task group."""
    from w8_rl.tinker.types import Trajectory, Transition, TokensWithLogprobs
    
    envs = builder.make_envs()
    trajectories = []

    for i, env in enumerate(envs):
        try:
            # 1. Start Game (with Retries for Single Emulator Stability)
            obs = None
            stop_condition = None
            for attempt in range(3):
                try:
                    obs, stop_condition = await asyncio.wait_for(
                        env.initial_observation(),
                        timeout=rollout_timeout,
                    )
                    break # Success
                except Exception as e:
                    logger.warning(f"Env {i} connection failed (attempt {attempt+1}/3): {e}")
                    await asyncio.sleep(5.0)
            
            if obs is None:
                raise RuntimeError(f"Failed to connect to Env {i} after retries")

            transitions = []
            done = False
            step_count = 0

            # 2. Play Game
            while not done and step_count < max_game_steps:
                # Sample Action from Policy
                if hasattr(policy, "sample_async"):
                    results = await asyncio.wait_for(
                        policy.sample_async([obs], max_tokens=max_tokens),
                        timeout=rollout_timeout,
                    )
                else:
                    results = policy.sample([obs])

                tokens = results[0]["tokens"]
                # Decode for logging visibility
                action_text = results[0].get("text", "") 
                # If using real Tinker, we might need to decode tokens manually if text is missing
                # But for now, we rely on the policy returning text or the log showing completion.
                
                logprobs = results[0].get("logprobs", [0.0] * len(tokens))

                # Execute Move in Emulator
                step_result = await asyncio.wait_for(
                    env.step(tokens),
                    timeout=rollout_timeout,
                )
                
                # VISIBILITY: Log the step
                logger.info(f"Env {i} Step {step_count}: Action='{step_result.logs.get('action_preview', 'unknown')}' Reward={step_result.reward:.2f}")

                # Record Transition
                transitions.append(Transition(
                    ob=obs,
                    ac=TokensWithLogprobs(tokens=tokens, logprobs=logprobs),
                    reward=step_result.reward,
                    episode_done=step_result.episode_done,
                    metrics=step_result.metrics,
                    logs=step_result.logs,
                ))

                # Update State
                obs = step_result.next_observation
                done = step_result.episode_done
                step_count += 1

            trajectories.append(Trajectory(transitions=transitions, final_ob=obs))
            logger.info(f"Task {builder.task_id} env {i}: {step_count} steps, reward={sum(t.reward for t in transitions):.4f}")

        except Exception as e:
            logger.error(f"Task {builder.task_id} env {i} failed: {e}")
            trajectories.append(Trajectory(transitions=[], final_ob=None))
        finally:
            await env.close()
            # Allow emulator to stabilize between rollouts
            await asyncio.sleep(5.0)

    return trajectories


async def train_step(
    batch_builders: List["W8RLEnvGroupBuilder"],
    policy: Any,
    training_client: "TinkerTrainingClient",
    max_tokens: int,
    max_game_steps: int,
    learning_rate: float,
    rollout_timeout: float = 600.0,
    level: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one GRPO training step."""
    from w8_rl.tinker.training import (
        AdamParams,
        compute_group_advantages,
        assemble_training_data,
        compute_training_metrics,
    )

    # 1. Rollouts
    trajectory_groups = []
    task_ids = []
    for builder in batch_builders:
        # Inject level into task_payload so EnvActor (via reset_external) receives it
        if level is not None:
            builder.task_payload["level"] = level
            
        trajectories = await run_group_rollouts(
            builder, policy, max_tokens, max_game_steps, rollout_timeout=rollout_timeout
        )
        trajectory_groups.append(trajectories)
        task_ids.extend([builder.task_id] * len(trajectories))

    # 2. Advantage (GRPO)
    group_advantages = compute_group_advantages(trajectory_groups, normalize=True)
    all_trajectories = [t for g in trajectory_groups for t in g]
    all_advantages = [a for g in group_advantages for a in g]

    # 3. Training Data
    datums = assemble_training_data(all_trajectories, all_advantages, task_ids=task_ids)
    if not datums:
        return {"skipped": True}

    # 4. Update Weights
    fwd_bwd_result = await training_client.forward_backward_async(datums)
    optim_result = await training_client.optim_step_async(AdamParams(lr=learning_rate))

    # 5. Metrics
    step_metrics = compute_training_metrics(datums, all_trajectories)
    step_metrics.update({
        "loss": optim_result.get("loss", fwd_bwd_result.get("loss", 0.0)),
        "lr": learning_rate,
        "num_groups": len(batch_builders),
    })

    return step_metrics


async def run_training(args: argparse.Namespace) -> None:
    """Main training loop."""
    from w8_rl.tinker import (
        W8RLRenderer,
        W8RLRLDataset,
        load_griddly_tasks,
        load_tokenizer,
        StubPolicy,
        MockTinkerClient,
        init_ray_if_needed,
    )
    from w8_rl.tinker.training import TinkerTrainingClient
    from w8_rl.tinker.curriculum import create_curriculum

    # Init Ray
    ray_address = os.environ.get("RAY_ADDRESS", "ray://griddly-ray-head:10001")
    init_ray_if_needed(address=ray_address)

    # Setup Components
    tokenizer = load_tokenizer(args.model)
    renderer = W8RLRenderer(tokenizer=tokenizer)
    
    if args.policy == "stub":
        policy = StubPolicy(tokenizer=tokenizer)
        training_client = TinkerTrainingClient(None, args.model, allow_mock=True)
    else:
        from w8_rl.tinker import get_tinker_client
        policy = get_tinker_client(args.model)
        import tinker
        service = tinker.ServiceClient(api_key=os.environ.get("TINKER_API_KEY"))
        training_client = TinkerTrainingClient(service, args.model, lora_rank=args.lora_rank)

    if args.regret_task_set and args.task_id:
        raise ValueError("Use either --task-id or --regret-task-set, not both")
    if args.regret_task_set and args.curriculum != "none":
        raise ValueError("--regret-task-set requires --curriculum none so JSON order is preserved")

    # Load All Enriched Tasks
    tasks = load_griddly_tasks(args.task_dir, limit=args.limit)

    regret_task_order: List[str] = []
    if args.regret_task_set:
        regret_task_order = load_regret_task_order(args.regret_task_set)
        tasks, missing = select_tasks_in_order(tasks, regret_task_order)
        logger.info(
            "Loaded regret task set: path=%s trainable_rows=%d matched_tasks=%d",
            args.regret_task_set,
            len(regret_task_order),
            len(tasks),
        )
        if missing:
            logger.warning(
                "Regret task set references %d task(s) not found under %s: %s",
                len(missing),
                args.task_dir,
                missing[:10],
            )
    
    # Filter by task_id if provided
    if args.task_id:
        tasks = [t for t in tasks if t["instance_id"] == args.task_id]
        if not tasks:
            logger.error(f"Task ID '{args.task_id}' not found in {args.task_dir}")
            return
        logger.info(f"Filtered for specific task: {args.task_id}")

    if not tasks:
        logger.error("No tasks found.")
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "metrics.jsonl"
    if args.regret_task_set:
        task_order_file = output_dir / "regret_task_order.json"
        with open(task_order_file, "w") as f:
            json.dump(
                {
                    "regret_task_set": args.regret_task_set,
                    "task_count": len(tasks),
                    "task_ids": [
                        task.get("instance_id", task.get("task_id", "unknown"))
                        for task in tasks
                    ],
                },
                f,
                indent=2,
            )
            f.write("\n")
        logger.info(f"Saved regret task training order to {task_order_file}")
    
    # Curriculum mode or standard training
    if args.curriculum != "none":
        logger.info(f"=== Curriculum Mode: {args.curriculum} ===")
        curriculum = create_curriculum(
            tasks=tasks,
            mode=args.curriculum,
            iterations_per_stage=args.iterations_per_stage,
            max_levels=args.max_levels,
            initial_lr=args.learning_rate,
            lr_decay=args.lr_decay,
            initial_group_size=args.group_size,
            initial_max_steps=args.max_steps,
            max_steps_increase=args.max_steps_increase,
        )
        
        # Save curriculum schedule
        curriculum.save_schedule(str(output_dir / "curriculum_schedule.json"))
        
        logger.info(f"Total curriculum stages: {len(curriculum.stages)}")
        logger.info(f"Total iterations: {curriculum.total_iterations()}")
        
        global_step = 0
        
        for stage in curriculum.iter_stages():
            logger.info(f"\n{'='*60}")
            logger.info(f"=== {stage} ===")
            logger.info(f"{'='*60}")
            logger.info(f"Tasks: {stage.task_ids}")
            logger.info(f"Level: {stage.level if stage.level is not None else 'all'}")
            logger.info(f"Iterations: {stage.iterations}")
            logger.info(f"Learning Rate: {stage.learning_rate:.2e}")
            logger.info(f"Group Size: {stage.group_size}")
            logger.info(f"Max Steps: {stage.max_steps}")
            
            # Filter tasks for this stage
            stage_tasks = [t for t in tasks if t.get("instance_id") in stage.task_ids or t.get("task_id") in stage.task_ids]
            
            if not stage_tasks:
                logger.warning(f"No tasks found for stage {stage.stage_id}, skipping")
                continue
            
            # Create dataset for this stage
            dataset = W8RLRLDataset(
                tasks=stage_tasks,
                renderer=renderer,
                group_size=stage.group_size,
                batch_size=args.groups_per_batch,
                max_tokens=args.max_tokens,
                shuffle=args.shuffle_tasks,
            )
            
            # Train for stage.iterations
            for step in range(stage.iterations):
                global_step += 1
                logger.info(f"--- Stage {stage.stage_id} Step {step + 1}/{stage.iterations} (Global {global_step}) ---")
                
                batch_builders = dataset.get_batch(step)
                task_names = [b.task_id for b in batch_builders]
                logger.info(f"Training on: {task_names}")
                
                try:
                    metrics = await train_step(
                        batch_builders, policy, training_client,
                        args.max_tokens, stage.max_steps, stage.learning_rate,  # Use stage hyperparams
                        level=stage.level
                    )
                    
                    if metrics.get("skipped"):
                        continue
                    
                    # Add stage info to metrics
                    metrics["stage_id"] = stage.stage_id
                    metrics["stage_level"] = stage.level
                    metrics["global_step"] = global_step
                    
                    with open(metrics_file, "a") as f:
                        f.write(json.dumps(metrics) + "\n")
                    
                    logger.info(f"Loss={metrics['loss']:.4f}, Mean Reward={metrics['reward/mean']:.4f}")
                
                except Exception as e:
                    logger.error(f"Stage {stage.stage_id} Step {step} failed: {e}")
                    continue
        
        logger.info("\n" + "="*60)
        logger.info("Curriculum Training Complete!")
        logger.info(f"Total stages completed: {len(curriculum.stages)}")
        logger.info(f"Total iterations: {global_step}")
        logger.info("="*60)
    
    else:
        # Standard training (no curriculum)
        logger.info("=== Standard Training Mode ===")
        dataset = W8RLRLDataset(
            tasks=tasks,
            renderer=renderer,
            group_size=args.group_size,
            batch_size=args.groups_per_batch,
            max_tokens=args.max_tokens,
            shuffle=False if args.regret_task_set else True,
            weighted_sampling=False if args.regret_task_set else True,
        )
        
        for step in range(args.num_steps):
            logger.info(f"=== Training Step {step + 1}/{args.num_steps} ===")
            batch_builders = dataset.get_batch(step)
            
            # Log which tasks are being trained
            task_names = [b.task_id for b in batch_builders]
            logger.info(f"Training on tasks: {task_names}")
            
            try:
                metrics = await train_step(
                    batch_builders, policy, training_client, 
                    args.max_tokens, args.max_steps, args.learning_rate
                )
                
                if metrics.get("skipped"): continue
                
                with open(metrics_file, "a") as f:
                    f.write(json.dumps(metrics) + "\n")
                
                logger.info(f"Step {step}: Loss={metrics['loss']:.4f}, Mean Reward={metrics['reward/mean']:.4f}")

            except Exception as e:
                logger.error(f"Step {step} failed: {e}")
                continue

        logger.info("Training Complete!")

if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run_training(args))
