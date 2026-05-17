#!/usr/bin/env python3
"""
Unified Tinker RL training script for arbitrary task sets.

This script accepts all paths explicitly - no hardcoding. It works with any
task directory structure. Paths can be local, mounted, or external.

Usage:
    # All paths explicit (how train.sh calls this)
    python scripts/train_tinker.py \
        --task-dir /data/tasks \
        --policy-config /data/policy.json \
        --num-steps 100

    # Minimal (task-dir only)
    python scripts/train_tinker.py \
        --task-dir /mnt/external/my_tasks \
        --num-steps 50

CRITICAL: This script runs INSIDE the griddly-ray-worker-tinker container.
Paths should be container-relative (mounted via docker -v).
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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from w8_rl.tinker.dataset import W8RLEnvGroupBuilder
    from w8_rl.tinker.training import TinkerTrainingClient
    from w8_rl.tinker.types import Trajectory

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_TRAINING_PROVIDER = "Tinker"
DEFAULT_TRAINING_ALGORITHM = "GRPO with grouped rollouts and browser CDP rewards"


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Unified Tinker RL training for any benchmark family",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train with all paths explicit
    python scripts/train_tinker.py \\
        --task-dir /data/tasks \\
        --policy-config /data/policy.json \\
        --num-steps 100

    # Train with explicit overrides
    python scripts/train_tinker.py \\
        --task-dir /mnt/external/tasks \\
        --model Qwen/Qwen3-4B-Instruct-2507 \\
        --hard-task-bias 0.8 \\
        --num-steps 50
        """,
    )

    # === EXPLICIT PATH ARGUMENTS ===
    # These are the primary way to specify what to train on
    parser.add_argument(
        "--benchmark-dir",
        type=str,
        default=None,
        help="Benchmark directory containing policy.json, config.json, and tasks/",
    )
    parser.add_argument(
        "--policy-config",
        type=str,
        default=None,
        help="Path to policy.json configuration file",
    )
    parser.add_argument(
        "--task-dir",
        type=str,
        required=True,
        help="Directory containing task subdirectories",
    )
    parser.add_argument(
        "--benchmark-config",
        type=str,
        default=None,
        help="Path to config.json with training defaults (optional)",
    )

    # === TASK SELECTION ===
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of tasks to use",
    )
    parser.add_argument(
        "--min-difficulty",
        type=int,
        default=None,
        help="Minimum difficulty to include",
    )
    parser.add_argument(
        "--max-difficulty",
        type=int,
        default=None,
        help="Maximum difficulty to include",
    )

    # === HARD TASK BIASING ===
    parser.add_argument(
        "--hard-task-bias",
        type=float,
        default=0.7,
        help="Fraction of hard tasks per batch (0.0-1.0, default: 0.7)",
    )
    parser.add_argument(
        "--hard-threshold",
        type=int,
        default=5,
        help="Difficulty threshold for 'hard' classification (default: 5)",
    )
    parser.add_argument(
        "--no-weighted-sampling",
        action="store_true",
        help="Disable difficulty-weighted sampling",
    )

    # === MODEL CONFIGURATION ===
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
        help="Policy backend: tinker (real API) or stub (mock for testing)",
    )

    # === TRAINING HYPERPARAMETERS ===
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=4e-5,
        help="Learning rate (default: 4e-5)",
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
        default=4,
        help="GRPO K: rollouts per task (default: 4)",
    )
    parser.add_argument(
        "--groups-per-batch",
        type=int,
        default=2,
        help="Tasks per training step (default: 2)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=24576,
        help="Max generation tokens (default: 24576)",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=100,
        help="Number of training steps",
    )

    # === ROLLOUT CONFIGURATION ===
    parser.add_argument(
        "--rollout-timeout",
        type=int,
        default=300,
        help="Timeout in seconds per rollout (default: 300s)",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=4,
        help="Max concurrent rollouts (default: 4)",
    )

    # === OUTPUT CONFIGURATION ===
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/training",
        help="Output directory for results",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save checkpoint every N steps",
    )

    # === DEBUG OPTIONS ===
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Don't actually run training, just validate setup",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable detailed timing profiling",
    )

    return parser.parse_args()


def load_policy_config(policy_path: str | None, benchmark_dir: str | None) -> dict[str, Any]:
    """
    Load policy configuration from file.

    Args:
        policy_path: Explicit path to policy.json
        benchmark_dir: Benchmark directory to search for policy.json

    Returns:
        Policy configuration dict
    """
    # Try explicit path first
    if policy_path and Path(policy_path).exists():
        logger.info(f"Loading policy from: {policy_path}")
        with open(policy_path) as f:
            return json.load(f)

    # Try benchmark directory
    if benchmark_dir:
        policy_file = Path(benchmark_dir) / "policy.json"
        if policy_file.exists():
            logger.info(f"Loading policy from benchmark dir: {policy_file}")
            with open(policy_file) as f:
                return json.load(f)

    # Return empty config (use defaults)
    logger.warning("No policy config found, using defaults")
    return {}


def load_benchmark_config(config_path: str | None, benchmark_dir: str | None) -> dict[str, Any]:
    """
    Load benchmark configuration (training defaults) from file.

    Args:
        config_path: Explicit path to config.json
        benchmark_dir: Benchmark directory to search for config.json

    Returns:
        Benchmark configuration dict
    """
    # Try explicit path first
    if config_path and Path(config_path).exists():
        logger.info(f"Loading benchmark config from: {config_path}")
        with open(config_path) as f:
            return json.load(f)

    # Try benchmark directory
    if benchmark_dir:
        config_file = Path(benchmark_dir) / "config.json"
        if config_file.exists():
            logger.info(f"Loading benchmark config from: {config_file}")
            with open(config_file) as f:
                return json.load(f)

    # Return empty config
    return {}


def load_tasks(task_dir: str, limit: int | None = None) -> list[dict[str, Any]]:
    """
    Load task metadata from task directory.

    Args:
        task_dir: Directory containing task subdirectories
        limit: Maximum number of tasks to load

    Returns:
        List of task metadata dicts
    """
    task_path = Path(task_dir)
    if not task_path.exists():
        raise FileNotFoundError(f"Task directory not found: {task_dir}")

    tasks = []
    for subdir in sorted(task_path.iterdir()):
        if not subdir.is_dir():
            continue
        if subdir.name.startswith("."):
            continue

        metadata_file = subdir / "metadata.json"
        if not metadata_file.exists():
            logger.warning(f"No metadata.json in {subdir}, skipping")
            continue

        with open(metadata_file) as f:
            metadata = json.load(f)

        # Add task directory path to metadata
        metadata["_task_dir"] = str(subdir)

        # Load rubric if exists (for difficulty)
        rubric_file = subdir / "rubric.json"
        if rubric_file.exists():
            with open(rubric_file) as f:
                rubric = json.load(f)
            metadata["_rubric"] = rubric
            # Use rubric difficulty if not in metadata
            if "difficulty" not in metadata:
                metadata["difficulty"] = rubric.get("difficulty", 1)

        # Add reference_image path for Design2Code tasks
        reference_png = subdir / "reference.png"
        if reference_png.exists():
            metadata["reference_image"] = str(reference_png)
            logger.debug(f"Task {subdir.name}: reference_image={reference_png}")
        else:
            logger.debug(f"Task {subdir.name}: no reference.png found at {reference_png}")

        # Add reference_html path for Design2Code tasks
        reference_html = subdir / "reference.html"
        if reference_html.exists():
            metadata["reference_html"] = str(reference_html)

        tasks.append(metadata)

        if limit and len(tasks) >= limit:
            break

    logger.info(f"Loaded {len(tasks)} tasks from {task_dir}")
    return tasks


def filter_tasks_by_difficulty(
    tasks: list[dict[str, Any]],
    min_difficulty: int | None,
    max_difficulty: int | None,
) -> list[dict[str, Any]]:
    """Filter tasks by difficulty range."""
    filtered = []
    for task in tasks:
        difficulty = task.get("difficulty", 1)
        if min_difficulty is not None and difficulty < min_difficulty:
            continue
        if max_difficulty is not None and difficulty > max_difficulty:
            continue
        filtered.append(task)

    logger.info(
        f"Filtered to {len(filtered)} tasks "
        f"(difficulty: {min_difficulty or 0} - {max_difficulty or 'inf'})"
    )
    return filtered


async def run_training(args: argparse.Namespace) -> None:
    """Run the training loop."""
    provider = os.environ.get("TRAINING_PROVIDER", DEFAULT_TRAINING_PROVIDER)
    algorithm = os.environ.get("TRAINING_ALGORITHM", DEFAULT_TRAINING_ALGORITHM)
    sampling = "uniform" if args.no_weighted_sampling else "difficulty-weighted hard-task"
    logger.info("============================================================")
    logger.info("TINKER TRAINING CONFIGURATION")
    logger.info("============================================================")
    logger.info("Provider: %s", provider)
    logger.info("Model: %s", args.model)
    logger.info("Policy backend: %s", args.policy)
    logger.info("Algorithm: %s", algorithm)
    logger.info("Sampling algorithm: %s", sampling)
    logger.info("Task directory: %s", args.task_dir)
    logger.info("Benchmark directory: %s", args.benchmark_dir or "none")
    logger.info("Policy config: %s", args.policy_config or "none")
    logger.info("Benchmark config: %s", args.benchmark_config or "none")
    logger.info("Num steps: %s", args.num_steps)
    logger.info("Group size: %s", args.group_size)
    logger.info("Groups per batch: %s", args.groups_per_batch)
    logger.info("Learning rate: %s", args.learning_rate)
    logger.info("LoRA rank: %s", args.lora_rank)
    logger.info("Max tokens: %s", args.max_tokens)
    logger.info("Rollout timeout: %ss", args.rollout_timeout)
    logger.info("Max concurrent rollouts: %s", args.max_concurrent)
    logger.info("Output directory: %s", args.output_dir)
    logger.info("============================================================")

    # Load configurations
    policy_config = load_policy_config(args.policy_config, args.benchmark_dir)
    benchmark_config = load_benchmark_config(args.benchmark_config, args.benchmark_dir)

    # Log loaded configs
    if policy_config:
        logger.info(f"Policy: {policy_config.get('name', 'unnamed')}")
    if benchmark_config:
        logger.info(f"Benchmark: {benchmark_config.get('name', 'unnamed')}")

    # Load and filter tasks early (needed for dry-run validation)
    logger.info(f"Loading tasks from: {args.task_dir}")
    tasks = load_tasks(args.task_dir, args.limit)
    tasks = filter_tasks_by_difficulty(tasks, args.min_difficulty, args.max_difficulty)

    if not tasks:
        logger.error("No tasks found after filtering")
        return

    # Log difficulty distribution
    difficulty_dist: dict[int, int] = {}
    easy_count = 0
    hard_count = 0
    for task in tasks:
        d = task.get("difficulty", 1)
        difficulty_dist[d] = difficulty_dist.get(d, 0) + 1
        if d < args.hard_threshold:
            easy_count += 1
        else:
            hard_count += 1

    logger.info(f"Loaded {len(tasks)} tasks ({easy_count} easy, {hard_count} hard)")
    logger.info(f"Difficulty distribution: {difficulty_dist}")
    logger.info(
        f"Sampling: {'weighted' if not args.no_weighted_sampling else 'uniform'} "
        f"({int(args.hard_task_bias * 100)}% hard bias)"
    )

    # Dry run exits here - no heavy resource loading
    if args.dry_run:
        logger.info("=== DRY RUN VALIDATION PASSED ===")
        logger.info(f"Would train on {len(tasks)} tasks for {args.num_steps} steps")
        logger.info(f"Model: {args.model}, group_size={args.group_size}, batch_size={args.groups_per_batch}")
        return

    import ray
    from w8_rl.tinker.ray_utils import init_ray_if_needed

    # Initialize Ray
    ray_address = os.environ.get("RAY_ADDRESS", "local")
    init_ray_if_needed(address=ray_address)
    logger.info(f"Ray initialized (address={ray_address})")

    # Create shared Ray actors for resource efficiency (only for real training)
    from w8_rl.browser.cdp_pool import CDPPool
    from w8_rl.rewards.clip_server import CLIPServer

    cdp_url = os.environ.get("CDP_URL", "http://griddly-android-world:9224")
    logger.info(f"Creating CDPPool for {cdp_url}...")

    cdp_pool = CDPPool.options(  # type: ignore[attr-defined]
        name="cdp_pool",
        lifetime="detached",
        get_if_exists=True,
    ).remote(cdp_url)

    # Check if browser context isolation is supported
    try:
        supports_context = ray.get(cdp_pool.supports_browser_context.remote())
        if not supports_context:
            logger.warning(
                "CDPPool: BrowserContext not supported (mobile Chrome limitation). "
                "Disabling pool - each actor will create its own CDPClient."
            )
            cdp_pool = None
    except Exception as e:
        logger.warning(f"CDPPool check failed: {e}, disabling pool")
        cdp_pool = None

    # CLIP server is REQUIRED for real Tinker training
    # Skip only for MockTinker (stub policy)
    clip_server = None
    if args.policy != "stub":
        from w8_rl.rewards.clip_server import get_clip_server

        # Remote CLIPServer MUST exist - fail catastrophically if not found
        # This ensures the distributed architecture is working correctly
        logger.info("Connecting to remote CLIPServer in w8rl namespace...")
        logger.info("(If this fails, ensure griddly-clip-server container is running and healthy)")

        try:
            clip_server = get_clip_server(
                server_name="clip_server",
                namespace="w8rl",
                timeout_s=30.0,  # Give it more time to connect
            )
            logger.info("Connected to remote CLIPServer!")
        except ValueError as e:
            logger.error(
                "FATAL: Remote CLIPServer not found!\n"
                "The griddly-clip-server container must be running for real Tinker training.\n"
                "Start it with: docker compose -f docker-compose.ray.yml --profile standalone up -d griddly-clip-server\n"
                "Then wait for it to be healthy before running training.\n"
                f"Original error: {e}"
            )
            raise RuntimeError(
                "Remote CLIPServer not found. Cannot proceed with real Tinker training. "
                "Use --policy stub for MockTinker testing, or start the griddly-clip-server container."
            ) from e
    else:
        logger.info("Skipping CLIPServer (MockTinker stub policy)")

    # Load tokenizer
    model_name = args.model
    logger.info(f"Loading tokenizer: {model_name}")
    from w8_rl.tinker.compat import load_tokenizer
    tokenizer = load_tokenizer(model_name)

    # Create policy
    if args.policy == "stub":
        logger.info("Using MockTinker StubPolicy (NOT real Tinker - mock responses only)")
        from w8_rl.tinker.compat import StubPolicy
        policy = StubPolicy(tokenizer)
    else:
        logger.info(f"Using Tinker policy with model: {model_name}")
        from w8_rl.tinker.compat import get_tinker_client
        policy = get_tinker_client(model_name)

    # Create training client
    if args.policy == "stub":
        logger.info("Using MockTinkerClient (NOT real Tinker - no actual training)")
        from w8_rl.tinker.compat import MockTinkerClient
        training_client: "TinkerTrainingClient" = MockTinkerClient(model_name)  # type: ignore[assignment]
    else:
        import tinker
        from w8_rl.tinker.training import TinkerTrainingClient

        # Create Tinker ServiceClient first
        api_key = os.environ.get("TINKER_API_KEY")
        if not api_key:
            raise ValueError("TINKER_API_KEY environment variable is required for real Tinker training")
        service_client = tinker.ServiceClient(api_key=api_key)
        logger.info("Created Tinker ServiceClient for real training")

        training_client = TinkerTrainingClient(
            service_client=service_client,
            model_name=model_name,
            lora_rank=args.lora_rank,
        )

    # Create dataset with hard task biasing (tasks already loaded above)
    from w8_rl.tinker.dataset import W8RLRLDataset
    from w8_rl.tinker.renderer import W8RLRenderer

    # Wrap tokenizer in renderer
    renderer = W8RLRenderer(tokenizer=tokenizer)

    dataset = W8RLRLDataset(
        tasks=tasks,
        renderer=renderer,
        group_size=args.group_size,
        batch_size=args.groups_per_batch,
        max_tokens=args.max_tokens,
        cdp_pool_handle=cdp_pool,
        clip_server_handle=clip_server,
        hard_task_bias=args.hard_task_bias,
        hard_threshold=args.hard_threshold,
        weighted_sampling=not args.no_weighted_sampling,
    )

    num_batches = len(dataset)
    logger.info(
        f"Dataset: {num_batches} batches, group_size={args.group_size}, "
        f"batch_size={args.groups_per_batch}, "
        f"sampling={'weighted' if not args.no_weighted_sampling else 'uniform'} "
        f"({int(args.hard_task_bias * 100)}% hard)"
    )

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Metrics file
    metrics_file = output_dir / "metrics.jsonl"

    # Initialize training client for async operations (real Tinker only)
    if args.policy != "stub":
        logger.info("Initializing Tinker training client...")
        await training_client.ensure_training_client_async()
        logger.info("Tinker training client initialized!")

    # Training loop
    start_time = time.time()
    all_metrics: list[dict[str, Any]] = []

    for step in range(1, args.num_steps + 1):
        logger.info(f"=== Training Step {step}/{args.num_steps} ===")

        # Get batch of task groups
        batch_idx = (step - 1) % num_batches
        builders = dataset.get_batch(batch_idx)

        logger.info(f"Running rollouts for {len(builders)} tasks (max {args.max_concurrent} concurrent)...")

        # Run rollouts
        from w8_rl.tinker.types import Trajectory, Transition, TokensWithLogprobs

        trajectories: list[Trajectory] = []
        task_ids: list[str] = []

        for builder in builders:
            envs = builder.make_envs()

            # Initialize all environments and get initial observations
            init_tasks = [env.initial_observation() for env in envs]
            init_results = await asyncio.gather(*init_tasks, return_exceptions=True)

            # Phase 1: Collect all valid observations for batched sampling
            valid_envs: list[tuple[int, Any, Any, Any]] = []  # (idx, env, obs, stop_condition)
            for i, (env, init_result) in enumerate(zip(envs, init_results)):
                if isinstance(init_result, Exception):
                    logger.error(f"Task {builder.task_id} env {i}: init failed: {init_result}")
                    continue
                obs, stop_condition = init_result
                valid_envs.append((i, env, obs, stop_condition))

            if not valid_envs:
                logger.warning(f"Task {builder.task_id}: all envs failed to initialize")
                continue

            # Phase 2: BATCHED SAMPLING - call policy.sample() ONCE with all observations
            # This avoids sequential Tinker API queue delays (6+ min/retry × N envs)
            all_observations = [obs for _, _, obs, _ in valid_envs]
            logger.debug(f"Task {builder.task_id}: batched sampling {len(all_observations)} observations")

            samples = policy.sample(all_observations, max_tokens=args.max_tokens)

            # Phase 3: Step all environments in parallel
            async def step_env(env_data: tuple, sample: dict) -> tuple:
                """Step a single environment with its sampled action."""
                idx, env, obs, _ = env_data
                tokens = sample.get("tokens", [])
                logprobs = sample.get("logprobs", [])
                step_result = await env.step(tokens)
                return idx, env, obs, tokens, logprobs, step_result

            step_tasks = [
                step_env(env_data, sample)
                for env_data, sample in zip(valid_envs, samples)
            ]
            step_results = await asyncio.gather(*step_tasks, return_exceptions=True)

            # Phase 4: Process results and close environments
            close_tasks = []
            for result in step_results:
                if isinstance(result, Exception):
                    logger.error(f"Task {builder.task_id}: step failed: {result}")
                    continue

                idx, env, obs, tokens, logprobs, step_result = result

                logger.debug(
                    f"Task {builder.task_id} env {idx}: "
                    f"reward={step_result.reward:.4f}, done={step_result.episode_done}"
                )

                # Create proper Trajectory with Transition
                ac = TokensWithLogprobs(tokens=tokens, logprobs=logprobs)
                transition = Transition(
                    ob=obs,
                    ac=ac,
                    reward=step_result.reward,
                    episode_done=step_result.episode_done,
                )
                trajectory = Trajectory(
                    transitions=[transition],
                    final_ob=step_result.next_observation,
                )
                trajectories.append(trajectory)
                task_ids.append(builder.task_id)

                close_tasks.append(env.close())

            # Close all environments in parallel
            if close_tasks:
                await asyncio.gather(*close_tasks, return_exceptions=True)

        logger.info(f"Collected {len(trajectories)} trajectories from {len(builders)} tasks")

        # Compute advantages using group-relative policy optimization
        from w8_rl.tinker.training import compute_advantages_flat, assemble_training_data

        # Compute advantages for flat trajectory list (grouped by task with group_size consecutive)
        advantages = compute_advantages_flat(
            trajectories=trajectories,
            group_size=args.group_size,
            normalize=True,
        )

        # Convert to training datums
        datums = assemble_training_data(
            trajectories=trajectories,
            advantages=advantages,
            task_ids=task_ids,
        )

        logger.info(f"Running forward_backward with {len(datums)} datums")
        fb_result = await training_client.forward_backward_async(datums)
        loss = fb_result.get("loss", 0.0) if isinstance(fb_result, dict) else fb_result

        # Create optimizer params
        from w8_rl.tinker.training import AdamParams
        adam_params = AdamParams(lr=args.learning_rate)

        logger.info("Running optim_step")
        optim_result = await training_client.optim_step_async(adam_params)
        grad_norm = optim_result.get("grad_norm", 0.0) if isinstance(optim_result, dict) else optim_result

        # Compute metrics
        rewards = [sum(t.reward for t in traj.transitions) for traj in trajectories]
        step_metrics = {
            "step": step,
            "loss": loss,
            "grad_norm": grad_norm,
            "reward/mean": sum(rewards) / len(rewards) if rewards else 0,
            "reward/min": min(rewards) if rewards else 0,
            "reward/max": max(rewards) if rewards else 0,
            "num_trajectories": len(trajectories),
            "lr": args.learning_rate,
            "step_time_s": time.time() - start_time,
        }
        all_metrics.append(step_metrics)

        logger.info(
            f"Step {step}: loss={loss:.4f}, reward/mean={step_metrics['reward/mean']:.4f}, "
            f"grad_norm={grad_norm:.4f}"
        )

        # Save metrics
        with open(metrics_file, "a") as f:
            f.write(json.dumps(step_metrics) + "\n")

        # Save checkpoint
        if args.save_every and step % args.save_every == 0:
            checkpoint_file = output_dir / f"step_{step:04d}.json"
            with open(checkpoint_file, "w") as f:
                json.dump({
                    "step": step,
                    "metrics": step_metrics,
                    "config": vars(args),
                }, f, indent=2)
            logger.info(f"Saved checkpoint: {checkpoint_file}")

    # Training complete
    duration = time.time() - start_time
    summary = {
        "num_steps": args.num_steps,
        "duration_s": duration,
        "config": {
            "benchmark_dir": args.benchmark_dir,
            "policy_config": args.policy_config,
            "task_dir": args.task_dir,
            "model": args.model,
            "learning_rate": args.learning_rate,
            "lora_rank": args.lora_rank,
            "group_size": args.group_size,
            "groups_per_batch": args.groups_per_batch,
            "max_tokens": args.max_tokens,
            "hard_task_bias": args.hard_task_bias,
            "hard_threshold": args.hard_threshold,
            "weighted_sampling": not args.no_weighted_sampling,
        },
        "final_metrics": all_metrics[-1] if all_metrics else {},
        "avg_metrics": {
            "loss": sum(m["loss"] for m in all_metrics) / len(all_metrics) if all_metrics else 0,
            "reward_mean": sum(m["reward/mean"] for m in all_metrics) / len(all_metrics) if all_metrics else 0,
        },
    }

    summary_file = output_dir / "training_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Training complete: {summary}")
    logger.info(f"Results saved to {output_dir}")


def main() -> None:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logging.getLogger("w8_rl").setLevel(logging.DEBUG)

    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
